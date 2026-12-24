import test from "node:test";
import assert from "node:assert/strict";
import {hashCode,makeSession,verifySession,getConfig} from "../server/access.mjs";
import {handle} from "../server/handler.mjs";
const origin="https://booth.example.test",now=Date.parse("2027-01-15T23:30:00Z"),code="x".repeat(24),other="z".repeat(24);
const sample=(slug,code,references=true)=>({slug,name:"Event "+slug,brand:"Lumee Booth",codeHash:hashCode(code),startsAt:"2027-01-15T23:00:00Z",endsAt:"2027-01-16T02:00:00Z",references});
const entries=[sample("acme",code),sample("beta",other,false)];
const env={MEME_SESSION_SECRET:"s".repeat(64),MEME_EVENTS_JSON:JSON.stringify(entries),VERCEL:"1"};
const req=(action,event="acme",cookie="",body,requestOrigin=origin,extra="")=>new Request(origin+"/api/booth?action="+action+"&event="+event+extra,{method:body===undefined?"GET":"POST",headers:{...(cookie?{Cookie:cookie}:{}),...(body===undefined?{}:{"Content-Type":"application/json",Origin:requestOrigin})},...(body===undefined?{}:{body:JSON.stringify(body)})});
async function join(event="acme",key=code){return handle(req("join",event,"",{code:key}),env,now)}
test("event access is private; no credentials means no catalog or images",async()=>{
 for(const action of ["session","catalog","asset"]){assert.equal((await handle(req(action,"acme","",undefined,origin,"&id=absolute_cinema"),env,now)).status,401)}
 assert.equal((await join("acme",other)).status,401);assert.equal((await join("beta",code)).status,401);
 assert.equal((await handle(req("join","acme","",{code},"https://evil.example"),env,now)).status,403)
});
test("correct QR grants HttpOnly Secure session, exact 21 originals, no code or hash leak",async()=>{
 const r=await join();assert.equal(r.status,200);
 const c=r.headers.get("set-cookie");for(const attr of ["HttpOnly","Secure","SameSite=Strict","Path=/api"])assert(c.includes(attr));
 const payload=await r.json();assert(!JSON.stringify(payload).includes(entries[0].codeHash));assert(!JSON.stringify(payload).includes(code));assert.equal(payload.event.slug,"acme");
 const cookie=c.split(";")[0];const cat=await handle(req("catalog","acme",cookie),env,now);assert.equal(cat.status,200);assert.equal(cat.headers.get("cache-control"),"private, no-store, max-age=0");
 const poses=(await cat.json()).poses;assert.equal(poses.length,21);assert.equal(new Set(poses.map(p=>p.id)).size,21);
 for(const p of poses){const response=await handle(new Request(origin+p.image,{headers:{Cookie:cookie}}),env,now);assert.equal(response.status,200);assert(response.headers.get("content-type").startsWith("image/"));assert((await response.arrayBuffer()).byteLength>1000)}
 assert.equal((await handle(req("catalog","beta",cookie),env,now)).status,401);
 assert.equal((await handle(req("asset","acme",cookie,undefined,origin,"&id=../../access.mjs"),env,now)).status,404);
 assert.equal((await handle(req("catalog","acme",cookie+"bad"),env,now)).status,401);
});
test("start/end, neutral mode, invalid config, secret rotation, code rotation, leave",async()=>{
 const c=(await join()).headers.get("set-cookie").split(";")[0];
 assert.equal((await handle(req("join","acme","",{code}),env,Date.parse(entries[0].startsAt)-1)).status,403);
 assert.equal((await handle(req("catalog","acme",c),env,Date.parse(entries[0].endsAt))).status,410);
 const neutral=(await join("beta",other)).headers.get("set-cookie").split(";")[0];
 const data=await(await handle(req("catalog","beta",neutral),env,now)).json();assert(data.poses.every(p=>p.image===null&&p.name===p.neutralName));
 assert.equal((await handle(req("asset","beta",neutral,undefined,origin,"&id=absolute_cinema"),env,now)).status,403);
 const rotated={...env,MEME_EVENTS_JSON:JSON.stringify([sample("acme",other),entries[1]])};assert.equal((await handle(req("catalog","acme",c),rotated,now)).status,401);
 assert.equal((await handle(req("catalog","acme",c),{...env,MEME_SESSION_SECRET:"q".repeat(64)},now)).status,401);
 assert.equal((await handle(req("session","acme",c),{},now)).status,503);
 const leave=await handle(req("leave","acme",c,{}),env,now);assert.equal(leave.status,200);assert(leave.headers.get("set-cookie").includes("Max-Age=0"));
 assert.throws(()=>getConfig({...env,MEME_EVENTS_JSON:JSON.stringify([entries[0],entries[0]])}));
 const s=makeSession(getConfig(env).events.get("acme"),env.MEME_SESSION_SECRET,now);assert(verifySession(getConfig(env).events.get("acme"),env.MEME_SESSION_SECRET,s.token,now));
});
