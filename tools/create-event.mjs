import { randomBytes } from "node:crypto";
import { mkdir,writeFile } from "node:fs/promises";
import {parseArgs} from "node:util";
import {hashCode,getConfig,slugPattern} from "../server/access.mjs";
import {svg} from "./qr.mjs";
const {values:v}=parseArgs({options:{slug:{type:"string"},name:{type:"string"},start:{type:"string"},end:{type:"string"},base:{type:"string"},brand:{type:"string",default:"Lumee Booth"},sponsor:{type:"string",default:""},accent:{type:"string",default:"#EB5EA0"},references:{type:"boolean",default:false},help:{type:"boolean",short:"h"}}});
if(v.help||!v.slug||!v.name||!v.start||!v.base){
 console.log('Usage: npm run event -- --slug company-party --name "Company Holiday Party" --start "2027-01-15T18:00:00-05:00" --base "https://your-meme-booth.vercel.app" [--end ISO_TIME] [--brand "Lumee Booth"] [--sponsor "Company Name"] [--accent "#EB5EA0"] [--references]');
 console.log("Start must include timezone. Default event duration is exactly three hours. --references enables original artwork only after rights approval. The output folder contains confidential invitations.");
 process.exit(v.help?0:1)
}
if(!/^#[0-9a-fA-F]{6}$/.test(v.accent))throw Error("Accent must be a six-digit hex color.");
if(!slugPattern.test(v.slug))throw Error("Event ID must be lowercase letters, numbers and hyphens, 1–48 characters.");
if(!/T.*(?:Z|[+-]\d\d:\d\d)$/.test(v.start)||!Number.isFinite(Date.parse(v.start)))throw Error("Start must be ISO date-time with explicit timezone.");
const start=new Date(v.start),end=v.end?new Date(v.end):new Date(+start+3*3600000);
if(v.end&&!/T.*(?:Z|[+-]\d\d:\d\d)$/.test(v.end))throw Error("End must include explicit timezone.");
const base=new URL(v.base);if(!["https:","http:"].includes(base.protocol)||(base.protocol==="http:"&&!["localhost","127.0.0.1"].includes(base.hostname))||base.username||base.password||base.pathname!=="/"||base.search||base.hash)throw Error("Use the booth HTTPS origin only (HTTP localhost allowed).");
const code=randomBytes(18).toString("base64url");
const entry={slug:v.slug,name:v.name,brand:v.brand,sponsor:v.sponsor,accent:v.accent,startsAt:start.toISOString(),endsAt:end.toISOString(),codeHash:hashCode(code),references:v.references};
getConfig({MEME_SESSION_SECRET:"x".repeat(48),MEME_EVENTS_JSON:JSON.stringify([entry])});
const invite=new URL(base);invite.searchParams.set("e",entry.slug);invite.hash=code;
const qr=svg(invite.href);const out="private-event-kit/"+entry.slug+"-"+new Date().toISOString().replace(/[:.]/g,"-");
await mkdir(out,{recursive:true,mode:0o700});
const esc=s=>String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[c]));
await Promise.all([
 writeFile(out+"/event-entry.json",JSON.stringify(entry,null,2),{mode:0o600}),
 writeFile(out+"/vercel-env-value.txt",JSON.stringify([entry]),{mode:0o600}),
 writeFile(out+"/private-invite.txt",["PRIVATE GUEST INVITATION",entry.name,invite.href,"Event ID: "+entry.slug,"Access code: "+code,"Opens: "+entry.startsAt,"Closes: "+entry.endsAt,"Share only with event guests; anyone holding this link can enter during the event."].join("\n"),{mode:0o600}),
 writeFile(out+"/event-qr.svg",qr,{mode:0o600}),
 writeFile(out+"/printable-sign.html",`<!doctype html><html lang="en"><meta charset="utf-8"><title>${esc(entry.name)} • private QR sign</title><style>body{font:18px system-ui;text-align:center;margin:0;padding:35px;background:#fff8fb;color:#18131b}main{max-width:680px;margin:auto;border:6px solid ${esc(entry.accent)};border-radius:24px;padding:30px}h1{font-size:clamp(32px,6vw,54px);line-height:1.05;letter-spacing:-.05em}svg{width:min(80%,430px);height:auto}a{color:#942350;overflow-wrap:anywhere}.small{font-size:13px}@media print{body{padding:0;background:white}main{border:4px solid #eb5ea0}}</style><main><p>${esc(entry.brand)}</p><h1>${esc(entry.name)}<br>Become the meme.</h1><p>Scan to join your private 21-pose photo booth.</p>${qr}<p><a href="${esc(invite.href)}">Open the booth</a></p><p>Event ID: ${esc(entry.slug)}</p><p class="small">Private invitation. Opens ${esc(entry.startsAt)} · Closes ${esc(entry.endsAt)} (UTC)</p></main></html>`,{mode:0o600})
]);
console.log("Created private kit: "+out+"\nPaste vercel-env-value.txt into MEME_EVENTS_JSON for one event, or merge event-entry.json into your existing array. QR and invitation files contain the guest secret; do not commit them.");
