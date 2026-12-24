const image = src => new Promise((resolve,reject)=>{const i=new Image();i.onload=()=>resolve(i);i.onerror=reject;i.src=src});
export function captureCanvas(source,mirror=false){
 const w=source.videoWidth||source.naturalWidth,h=source.videoHeight||source.naturalHeight;
 if(!w||!h)throw Error("No photo frame");
 const canvas=document.createElement("canvas");canvas.width=1200;canvas.height=1500;
 const ctx=canvas.getContext("2d"),scale=Math.max(canvas.width/w,canvas.height/h);
 const dw=w*scale,dh=h*scale;
 if(mirror){ctx.translate(canvas.width,0);ctx.scale(-1,1)}
 ctx.drawImage(source,(canvas.width-dw)/2,(canvas.height-dh)/2,dw,dh);
 return canvas;
}
const blob=(canvas,type="image/jpeg",quality=.92)=>new Promise((resolve,reject)=>canvas.toBlob(b=>b?resolve(b):reject(Error("Export failed")),type,quality));
export const toPhoto=canvas=>blob(canvas);
function textFit(ctx,text,x,y,max,size,min=16){
 ctx.font="900 "+size+"px system-ui";while(ctx.measureText(text).width>max&&size>min){size--;ctx.font="900 "+size+"px system-ui"}ctx.fillText(text,x,y,max);
}
export async function makeKeepsake(record,event,format){
 const story=format==="story",canvas=document.createElement("canvas");
 canvas.width=story?1080:750;canvas.height=story?1920:1050;
 const ctx=canvas.getContext("2d"),w=canvas.width,h=canvas.height,accent=event.accent;
 ctx.fillStyle="#18131b";ctx.fillRect(0,0,w,h);
 ctx.strokeStyle=accent;ctx.lineWidth=8;ctx.strokeRect(24,24,w-48,h-48);
 ctx.fillStyle=accent;ctx.textAlign="center";
 textFit(ctx,event.brand.toUpperCase(),w/2,story?110:75,w-80,story?48:30);
 ctx.fillStyle="#f7e7ee";textFit(ctx,event.name,w/2,story?170:111,w-88,story?34:23);
 const im=await image(record.url);const x=45,y=story?220:140,ww=w-90,hh=story?1330:680;
 const k=Math.max(ww/im.naturalWidth,hh/im.naturalHeight);
 ctx.save();ctx.beginPath();ctx.rect(x,y,ww,hh);ctx.clip();ctx.drawImage(im,x+(ww-im.naturalWidth*k)/2,y+(hh-im.naturalHeight*k)/2,im.naturalWidth*k,im.naturalHeight*k);ctx.restore();
 ctx.fillStyle=accent;textFit(ctx,"MEME CHALLENGE "+String(record.number).padStart(2,"0"),w/2,story?1620:860,w-100,story?40:23);
 ctx.fillStyle="#fff";textFit(ctx,record.neutralName,w/2,story?1700:922,w-90,story?55:42);
 ctx.fillStyle="#e9c8d8";textFit(ctx,event.sponsor||"Original guest portrait",w/2,story?1770:973,w-90,story?28:22);
 return blob(canvas,"image/png");
}
export function downloadBlob(value,name){const u=URL.createObjectURL(value);const a=document.createElement("a");a.href=u;a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(u),60000)}
