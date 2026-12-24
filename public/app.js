import {captureCanvas,toPhoto,makeKeepsake,downloadBlob} from "./export.js";
const $=id=>document.getElementById(id);
const api=(action,slug)=>"/api/booth?action="+encodeURIComponent(action)+"&event="+encodeURIComponent(slug);
const get=async(action,slug,body)=>{
 const r=await fetch(api(action,slug),{method:body===undefined?"GET":"POST",credentials:"same-origin",cache:"no-store",...(body===undefined?{}:{headers:{"Content-Type":"application/json"},body:JSON.stringify(body)})});
 const data=await r.json();if(!r.ok){const e=Error(data.error||"Request failed.");e.code=data.code;e.status=r.status;throw e}return data;
};
let event=null,slug="",poses=[],chosen=null,filter="All",collection=[],record=null,clockOffset=0,heartbeat=null,clock=null,generation=0,stream=null,facing="user",photoSource=null,frame=0,visionRun=0,busy=false,opening=false,toastTimer;
const glyphs={"Two Hands":"🙌","Hands + Head":"🙀","Hand + Face":"🤫","One-Hand Gestures":"✌","Two-Hand Motion":"🙌","Full Body":"◇","Held Cup":"☕","Facial Expressions":"👀"};
const fmt=seconds=>{let s=Math.max(0,Math.ceil(seconds));return [Math.floor(s/3600),Math.floor(s%3600/60),s%60].map(n=>String(n).padStart(2,"0")).join(":")};
function toast(message){$("toast").textContent=message;$("toast").hidden=false;clearTimeout(toastTimer);toastTimer=setTimeout(()=>$("toast").hidden=true,3500)}
function status(message){$("cameraStatus").textContent=message}
function current(){return !!event&&Date.now()+clockOffset<Date.parse(event.endsAt)}
function controlState(){
 const source=!!(stream||photoSource);$("capture").disabled=!source||busy||!current();
 $("startCamera").disabled=!!stream||opening||busy||!current();$("flip").disabled=!stream||opening||busy;$("stopCamera").disabled=!source&&!opening;
 $("uploadButton").disabled=busy||opening||!current();
}
function revokeCollection(){for(const r of collection)URL.revokeObjectURL(r.url);collection=[];record=null;}
function lock(message){
 generation++;stopCamera();clearInterval(heartbeat);clearInterval(clock);heartbeat=clock=null;event=null;poses=[];chosen=null;filter="All";revokeCollection();
 if($("preview").open)$("preview").close();$("previewImage").removeAttribute("src");$("reference").replaceChildren();$("poses").replaceChildren();$("saved").replaceChildren();$("studio").hidden=true;$("experience").hidden=true;$("leave").hidden=true;$("gate").hidden=false;document.title="Lumee Booth | Private Meme Studio";$("gateStatus").textContent=message||"Scan your invitation QR code to enter.";document.documentElement.style.removeProperty("--pink");
}
function updateClock(){
 if(!event)return;
 let left=(Date.parse(event.endsAt)-Date.now()-clockOffset)/1000;
 if(left<=0){lock("This event has ended. Your downloaded photos remain yours.");return}
 $("timeLeft").textContent="Event closes in "+fmt(left);
}
async function verify(){
 if(!event)return false;
 const g=generation,activeSlug=slug;
 try{
  const result=await get("session",activeSlug);if(g!==generation||!event)return false;
  clockOffset=result.serverTime-Date.now();event=result.event;updateClock();return current();
 }catch(e){
  if(g!==generation)return false;
  // Fail closed if connectivity/session is lost. No indefinite guest use beyond the event.
  lock(e.status?e.message:"Connection lost. Reconnect and scan your invitation again. Unsaved photos from this tab were cleared.");return false;
 }
}
function setUrl(id){history.replaceState(null,"","/?e="+encodeURIComponent(id))}
async function join(id,code){
 if(opening)return;opening=true;$("join").disabled=true;$("gateStatus").textContent="Checking event access…";
 try{
  const result=await get("join",id,{code});
  await openEvent(id,result);
 }catch(e){$("gateStatus").textContent=e.message||"Unable to join. Try again."}
 finally{opening=false;$("join").disabled=false;controlState();}
}
async function openEvent(id,result){
 const list=await get("catalog",id);
 if(list.poses.length!==21)throw Error("Pose library unavailable.");
 slug=id;event=result.event;poses=list.poses;clockOffset=result.serverTime-Date.now();
 if(!current()){lock("This event has ended.");return}
 document.documentElement.style.setProperty("--pink",event.accent);
 $("gate").hidden=true;$("experience").hidden=false;$("leave").hidden=false;$("invite").value="";
 $("eventName").textContent=event.name;$("eventBrand").textContent=event.sponsor?event.brand+" × "+event.sponsor:event.brand;$("footerBrand").textContent=event.brand;
 document.title=event.name+" | Meme Booth Studio";setUrl(slug);renderFilters();renderPoses();renderCollection();updateClock();
 clearInterval(heartbeat);clearInterval(clock);heartbeat=setInterval(verify,60000);clock=setInterval(updateClock,1000);
}
$("joinForm").addEventListener("submit",e=>{e.preventDefault();const id=$("eventId").value.trim().toLowerCase();const code=$("invite").value.trim();join(id,code)});
$("leave").addEventListener("click",async()=>{const e=slug;lock("You have left the event.");try{await get("leave",e,{})}catch{}history.replaceState(null,"","/");$("eventId").value=""});
function imageFor(p){
 if(!p.image){const span=document.createElement("span");span.className="pose-placeholder";span.textContent=glyphs[p.category]||"✦";span.setAttribute("aria-hidden","true");return span}
 const img=document.createElement("img");img.src=p.image;img.alt=p.name+" reference";img.loading="lazy";img.decoding="async";
 img.addEventListener("error",()=>{const span=document.createElement("span");span.className="pose-placeholder";span.textContent=glyphs[p.category]||"✦";span.setAttribute("aria-label","Image unavailable");img.replaceWith(span)},{once:true});return img;
}
function renderFilters(){
 $("filters").replaceChildren();
 const filters=["All","Facial Expressions","One-Hand Gestures","Hand + Face","Two Hands","Hands + Head","Two-Hand Motion","Full Body","Held Cup"];
 for(const cat of filters){const b=document.createElement("button");b.className="chip";b.textContent=cat==="All"?"All (21)":cat;b.setAttribute("aria-pressed",String(filter===cat));b.onclick=()=>{filter=cat;renderFilters();renderPoses()};$("filters").append(b)}
}
function renderPoses(){
 $("poses").replaceChildren();const q=$("search").value.trim().toLowerCase(),list=poses.filter(p=>(filter==="All"||filter===p.category)&&[p.name,p.category,p.instructions].join(" ").toLowerCase().includes(q));
 $("results").textContent=list.length+" of "+poses.length+" challenges";
 for(const p of list){
 const b=document.createElement("button");b.className="pose";b.type="button";b.append(imageFor(p));
 const text=document.createElement("span");text.className="pose-text";
 const title=document.createElement("strong");title.textContent=p.name;
 const description=document.createElement("small");description.textContent=p.instructions;
 const cta=document.createElement("span");cta.className="select";cta.textContent=collection.some(r=>r.id===p.id)?"✓ Collected · Try again":"Try pose →";
 text.append(title,description,cta);b.append(text);b.onclick=()=>pick(p);$("poses").append(b);
 }
 if(!list.length){const p=document.createElement("p");p.textContent="No matching challenges. Try another search."; $("poses").append(p)}
}
$("search").addEventListener("input",renderPoses);
$("random").onclick=()=>{if(poses.length){const remaining=poses.filter(p=>!collection.some(r=>r.id===p.id));const pool=remaining.length?remaining:poses;pick(pool[Math.floor(Math.random()*pool.length)])}};
$("nextPose").onclick=()=>{if(chosen)pick(poses[(poses.indexOf(chosen)+1)%poses.length])};
$("goCollection").onclick=()=>$("collection").scrollIntoView({behavior:"smooth"});
function pick(p){
 if(!current())return;
 stopCamera();chosen=p;$("studio").hidden=false;$("reference").replaceChildren(imageFor(p));
 $("selectedName").textContent=p.name;$("selectedCategory").textContent=p.category;$("instructions").textContent=p.instructions;
 $("assistLabel").textContent=p.assisted?"Optional live pose assistance":"Manual prop challenge";
 $("assist").disabled=!p.assisted;$("auto").disabled=!p.assisted||!$("assist").checked;$("auto").checked=false;
 status("Camera off. Tap Start camera when ready.");controlState();$("studio").scrollIntoView({behavior:"smooth",block:"start"});
}
$("closeStudio").onclick=()=>{stopCamera();$("studio").hidden=true;$("gallery").scrollIntoView({behavior:"smooth"})};
function endVision(){visionRun++;cancelAnimationFrame(frame);$("match").hidden=true;}
function stopCamera(){
 generation++;endVision();if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;
 $("video").srcObject=null;$("video").hidden=true;
 if(photoSource){URL.revokeObjectURL(photoSource);photoSource=null}
 $("fallbackPreview").removeAttribute("src");$("fallbackPreview").hidden=true;$("cameraIdle").hidden=false;$("timer").hidden=true;
 busy=false;opening=false;status("Camera is off.");controlState();
}
async function startCamera(){
 if(!chosen||!current()||opening)return;
 stopCamera();const g=generation;opening=true;status("Requesting camera permission…");controlState();
 try{
  if(!navigator.mediaDevices?.getUserMedia)throw Error("Camera needs HTTPS and a supported browser.");
  const s=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:{ideal:facing},width:{ideal:1280},height:{ideal:1280}}});
  if(g!==generation||!current()){s.getTracks().forEach(t=>t.stop());return}
  stream=s;const v=$("video");v.srcObject=s;v.classList.toggle("mirror",facing==="user");v.hidden=false;$("cameraIdle").hidden=true;
  await v.play();if(g!==generation)return;
  status("Camera ready. You can take a photo at any time.");
  if($("assist").checked&&chosen.assisted)startVision();
 }catch(e){if(g===generation){if(stream){stream.getTracks().forEach(t=>t.stop());stream=null;} $("video").srcObject=null;$("video").hidden=true;$("cameraIdle").hidden=false;status("Camera unavailable. Allow camera access in your browser, or use a photo from your device.")}}
 finally{if(g===generation){opening=false;controlState();}}
}
$("startCamera").onclick=startCamera;$("stopCamera").onclick=stopCamera;
$("flip").onclick=()=>{facing=facing==="user"?"environment":"user";startCamera()};
$("assist").onchange=()=>{endVision();$("auto").disabled=!$("assist").checked||!chosen?.assisted;if(!$("assist").checked)$("auto").checked=false;if($("assist").checked&&stream&&chosen?.assisted)startVision();else status("Manual capture ready.")};
async function startVision(){
 endVision();const vRun=visionRun,poseId=chosen.id;
 status("Loading browser pose assistance… manual capture is available.");
 try{
 const {createVision}=await import("./vision.js");const detector=await createVision(poseId);
 if(vRun!==visionRun||!stream)return;
 if(detector.manual){status("Manual capture ready.");return}
 status("Try the selected pose. Hold a match briefly, or tap Take photo.");
 let last=0,hold=0,latched=false;
 function loop(now){
  if(vRun!==visionRun||!stream||!current())return;
  if(now-last>=145&&$("video").readyState>=2&&!busy){
   last=now;
   try{
    const matched=detector.check($("video"),now);
    $("match").hidden=!matched;
    if(!matched){hold=0;latched=false}else{
     if(!hold)hold=now;
     if(!latched&&now-hold>=1000){latched=true;if($("auto").checked)capture();}
    }
   }catch(e){endVision();status("Pose assistance stopped. Manual capture is available.");return;}
  }
  frame=requestAnimationFrame(loop);
 }
 frame=requestAnimationFrame(loop);
 }catch{if(vRun===visionRun){status("Pose assistance could not load. Manual capture is available.");}}
}
$("uploadButton").onclick=()=>$("file").click();
$("file").onchange=async()=>{
 const f=$("file").files?.[0];$("file").value="";
 if(!f||!current())return;
 if(!f.type.startsWith("image/")||f.size>20*1024*1024){toast("Choose an image smaller than 20 MB.");return}
 stopCamera();const g=generation,url=URL.createObjectURL(f);photoSource=url;const img=$("fallbackPreview");img.src=url;
 try{await img.decode();if(g!==generation)return;img.hidden=false;$("cameraIdle").hidden=true;status("Photo selected. Tap Take photo to make your keepsake.");controlState()}catch{if(g===generation){stopCamera();toast("That image could not be opened. Try a JPEG or PNG.")}}
};
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
async function capture(){
 if(busy||!chosen||!current()||(!stream&&!photoSource))return;
 busy=true;const g=generation;controlState();
 try{
  // Check session at capture time, not just at page load.
  if(!await verify()||g!==generation)return;
  const timer=$("timer");timer.hidden=false;
  for(let n=3;n>0;n--){if(g!==generation||!current())return;timer.textContent=String(n);await sleep(1000)}
  if(g!==generation||!current())return;
  const canvas=captureCanvas(photoSource?$("fallbackPreview"):$("video"),!photoSource&&facing==="user");
  const b=await toPhoto(canvas);if(g!==generation||!current())return;
  const r={id:chosen.id,number:chosen.number,name:chosen.name,neutralName:chosen.neutralName,blob:b,url:URL.createObjectURL(b),uid:crypto.randomUUID()};
  if(collection.length>=60){const old=collection.shift();URL.revokeObjectURL(old.url)}
  collection.push(r);stopCamera();renderCollection();renderPoses();showPreview(r);
 }catch{toast("Unable to capture this photo. Try again.")}
 finally{if(g===generation){busy=false;$("timer").hidden=true;controlState()}}
}
$("capture").onclick=capture;
function renderCollection(){
 const unique=new Set(collection.map(r=>r.id)); $("collectionCount").textContent=unique.size+" / 21";
 $("progress").style.width=unique.size/21*100+"%";$("stamps").replaceChildren();
 for(const pose of poses){const s=document.createElement("i");s.textContent=unique.has(pose.id)?"✓":pose.number;s.classList.toggle("done",unique.has(pose.id));$("stamps").append(s)}
 $("saved").replaceChildren();$("emptyCollection").hidden=!!collection.length;
 for(const r of [...collection].reverse()){const b=document.createElement("button");const i=document.createElement("img");i.src=r.url;i.alt=r.neutralName+" portrait";i.loading="lazy";const t=document.createElement("strong");t.textContent=r.neutralName;b.append(i,t);b.onclick=()=>showPreview(r);$("saved").append(b)}
}
function showPreview(r){if(!current())return;record=r;$("previewImage").src=r.url;$("previewPose").textContent=r.neutralName+" · "+event.name;if(!$("preview").open)$("preview").showModal();}
$("closePreview").onclick=()=>$("preview").close();
$("retake").onclick=()=>{$("preview").close();$("studio").hidden=true;$("gallery").scrollIntoView({behavior:"smooth"})};
$("clear").onclick=()=>{if(collection.length&&confirm("Clear photos from this open tab? Downloaded files will remain.")){revokeCollection();renderCollection();renderPoses()}};
async function exportCard(format,share=false){
 if(!current()||!record)return;
 // Web Share requires a fresh user gesture. Resolve image building first; if the OS declines, use download.
 const active=event,r=record;
 try{
 if(format==="photo"){downloadBlob(r.blob,"lumee-"+r.id+".jpg");return}
 const b=await makeKeepsake(r,active,format);if(!current()||event.slug!==active.slug)return;
 const name="lumee-"+r.id+"-"+format+".png";
 if(share){const file=new File([b],name,{type:"image/png"});if(navigator.canShare?.({files:[file]})){try{await navigator.share({files:[file],title:r.neutralName});return}catch(e){if(e.name==="AbortError")return}}}
 downloadBlob(b,name);if(share)toast("Card downloaded. Share it from your photo or file app.");
 }catch{toast("Unable to export. Try again.")}}
$("savePhoto").onclick=()=>exportCard("photo");$("saveCard").onclick=()=>exportCard("card");$("saveStory").onclick=()=>exportCard("story");$("share").onclick=()=>exportCard("card",true);
document.addEventListener("visibilitychange",()=>{if(document.hidden){stopCamera()}else if(event){verify()}});
window.addEventListener("pagehide",()=>stopCamera());
(async()=>{
 const u=new URL(location.href);const id=u.searchParams.get("e")||"";const code=u.hash.slice(1);
 if(u.hash)history.replaceState(null,"",u.pathname+u.search);
 if(id)$("eventId").value=id;
 if(id&&/^[A-Za-z0-9_-]{22,128}$/.test(code)){ $("invite").value=code;await join(id,code);return}
 if(id){try{const s=await get("session",id);await openEvent(id,s)}catch(e){$("gateStatus").textContent=e.code==="unauthorized"?"Enter your invitation code or scan the event QR.":e.message||"Scan the event QR to enter."}}
})();
