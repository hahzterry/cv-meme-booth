import { createHash, createHmac, randomBytes, timingSafeEqual } from "node:crypto";
export const slugPattern=/^[a-z0-9][a-z0-9-]{0,47}$/;
export const hashCode = value => createHash("sha256").update(value).digest("hex");
const equal=(a,b)=>{if(typeof a!=="string"||typeof b!=="string")return false;const x=Buffer.from(a),y=Buffer.from(b);return x.length===y.length&&timingSafeEqual(x,y)};
const clean=(v,max)=>typeof v==="string"?v.trim().slice(0,max):"";
const time=v=>typeof v==="string"&&/T.*(?:Z|[+-]\d\d:\d\d)$/.test(v)?Date.parse(v):NaN;
export function getConfig(env=process.env){
 const secret=env.MEME_SESSION_SECRET;
 if(!secret||secret.length<43)throw Error("Invalid server configuration: session secret missing or too short.");
 const entries=JSON.parse(env.MEME_EVENTS_JSON||"[]");
 if(!Array.isArray(entries)||entries.length>100)throw Error("Invalid events configuration.");
 const events=new Map();
 for(const raw of entries){
  const start=time(raw.startsAt),end=time(raw.endsAt);
  if(!raw||typeof raw.slug!=="string"||!slugPattern.test(raw.slug)||events.has(raw.slug)||!clean(raw.name,80)||!Number.isFinite(start)||!Number.isFinite(end)||end<=start||end-start>86400000||!(/^[a-f0-9]{64}$/.test(raw.codeHash||"")))throw Error("Invalid event entry.");
  events.set(raw.slug,{slug:raw.slug,name:clean(raw.name,80),brand:clean(raw.brand,60)||"Lumee Booth",sponsor:clean(raw.sponsor,60),accent:/^#[0-9a-fA-F]{6}$/.test(raw.accent||"")?raw.accent:"#EB5EA0",startsAt:new Date(start).toISOString(),endsAt:new Date(end).toISOString(),start,end,codeHash:raw.codeHash,references:raw.references===true});
 }
 return {secret,events};
}
export const eventStatus=(event,now=Date.now())=>!event?"missing":now<event.start?"early":now>=event.end?"closed":"open";
export const validCode=(event,code)=>!!event&&typeof code==="string"&&/^[A-Za-z0-9_-]{22,128}$/.test(code)&&equal(hashCode(code),event.codeHash);
const revision=e=>hashCode([e.slug,e.codeHash,e.start,e.end].join(":"));
const sign=(value,secret)=>createHmac("sha256",secret).update(value).digest("base64url");
export const cookieName=slug=>"mb_"+slug.replaceAll("-","_");
export function makeSession(event,secret,now=Date.now()){
 const exp=Math.min(event.end,now+12*3600000);
 const payload=Buffer.from(JSON.stringify({e:event.slug,rev:revision(event),exp,n:randomBytes(12).toString("base64url")})).toString("base64url");
 return {token:payload+"."+sign(payload,secret),exp};
}
export function verifySession(event,secret,token,now=Date.now()){
 if(eventStatus(event,now)!=="open"||typeof token!=="string"||token.length>1500)return false;
 const parts=token.split(".");
 if(parts.length!==2||!equal(sign(parts[0],secret),parts[1]))return false;
 try{const p=JSON.parse(Buffer.from(parts[0],"base64url").toString());return p.e===event.slug&&p.rev===revision(event)&&Number.isFinite(p.exp)&&p.exp>now&&p.exp<=event.end;}catch{return false}
}
export function publicEvent(e){return {slug:e.slug,name:e.name,brand:e.brand,sponsor:e.sponsor,accent:e.accent,startsAt:e.startsAt,endsAt:e.endsAt,references:e.references}}
export function readCookie(req,name){return (req.headers.get("cookie")||"").split(";").map(x=>x.trim()).find(x=>x.startsWith(name+"="))?.slice(name.length+1)||""}
export function cookie(event,token,maxAge,secure=true){return cookieName(event.slug)+"="+token+"; Path=/api; Max-Age="+Math.max(0,Math.floor(maxAge))+"; HttpOnly; SameSite=Strict"+(secure?"; Secure":"")}
