import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { getConfig,eventStatus,validCode,makeSession,verifySession,cookieName,cookie,readCookie,publicEvent,slugPattern } from "./access.mjs";
const ASSETS=join(process.cwd(),"server","assets");
const source=JSON.parse(await readFile(join(ASSETS,"catalog.json"),"utf8"));
const byId=new Map(source.map((m,i)=>[m.id,{...m,index:i+1}]));
const headers={"Cache-Control":"private, no-store, max-age=0","X-Content-Type-Options":"nosniff","Referrer-Policy":"no-referrer","X-Robots-Tag":"noindex, nofollow"};
const json=(data,status=200,extra={})=>new Response(JSON.stringify(data),{status,headers:{...headers,"Content-Type":"application/json; charset=utf-8",...extra}});
const error=(message,status=400,code="error")=>json({error:message,code},status);
function sameOrigin(req,url){try{return new URL(req.headers.get("origin")).origin===url.origin}catch{return false}}
const eventUnavailable=e=>e==="early"?error("This event has not opened yet. Try again at your scheduled start time.",403,"early"):e==="closed"?error("This event has ended.",410,"closed"):error("That event or access code is not valid.",401,"invalid");
export async function handle(req,env=process.env,now=Date.now()){
 try{
 const url=new URL(req.url),action=url.searchParams.get("action")||"session",slug=url.searchParams.get("event")||"";
 if(!slugPattern.test(slug))return error("Enter your event ID.",400,"invalid");
 let cfg;try{cfg=getConfig(env)}catch{return error("Event service is not configured. Contact Lumee Booth.",503,"configuration")}
 const event=cfg.events.get(slug);
 const status=eventStatus(event,now);
 const secured=url.protocol==="https:"||env.VERCEL==="1";
 if(action==="join"){
   if(req.method!=="POST")return error("Method not allowed.",405);
   if(!sameOrigin(req,url))return error("Request origin rejected.",403);
   if(!req.headers.get("content-type")?.startsWith("application/json"))return error("JSON required.",415);
   if(Number(req.headers.get("content-length"))>2048)return error("Request too large.",413);
   const reader=req.body?.getReader();if(!reader)return error("Missing body.");
   let size=0,parts=[];for(;;){const {done,value}=await reader.read();if(done)break;size+=value.length;if(size>2048){await reader.cancel();return error("Request too large.",413)}parts.push(Buffer.from(value))}
   let payload;try{payload=JSON.parse(Buffer.concat(parts).toString())}catch{return error("Invalid request.")}
   if(!validCode(event,payload?.code))return error("That event or access code is not valid.",401,"invalid");
   if(status!=="open")return eventUnavailable(status);
   const s=makeSession(event,cfg.secret,now);
   return json({event:publicEvent(event),serverTime:now,sessionExpiresAt:s.exp},200,{"Set-Cookie":cookie(event,s.token,(s.exp-now)/1000,secured)});
 }
 if(action==="leave"){
   if(req.method!=="POST"||!sameOrigin(req,url))return error("Request rejected.",403);
   return json({ok:true},200,{"Set-Cookie":cookie({slug},"",0,secured)});
 }
 if(req.method!=="GET")return error("Method not allowed.",405);
 if(status!=="open")return eventUnavailable(status);
 const token=readCookie(req,cookieName(slug));
 if(!verifySession(event,cfg.secret,token,now))return error("Scan the event QR code or enter your access code.",401,"unauthorized");
 if(action==="session")return json({event:publicEvent(event),serverTime:now});
 if(action==="catalog")return json({poses:source.map((m,i)=>({id:m.id,number:i+1,name:event.references?m.name:m.guest_name,neutralName:m.guest_name,category:m.category,instructions:m.pose_en,assisted:!["hide_the_pain_harold"].includes(m.id),image:event.references?"/api/booth?action=asset&event="+encodeURIComponent(slug)+"&id="+encodeURIComponent(m.id):null}))});
 if(action==="asset"){
   if(!event.references)return error("Reference mode disabled.",403);
   const entry=byId.get(url.searchParams.get("id"));
   if(!entry)return error("Not found.",404);
   // File paths only come from the bundled catalog, not request input.
   const bytes=await readFile(join(ASSETS,entry.file));
   return new Response(bytes,{headers:{...headers,"Content-Type":entry.file.endsWith(".png")?"image/png":"image/jpeg"}});
 }
 return error("Not found.",404);
 }catch(e){console.error("Booth request failed:",e?.name||"Error");return error("Event service unavailable. Try again.",500)}
}
