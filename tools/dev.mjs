import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { resolve, extname } from "node:path";
import { handle } from "../server/handler.mjs";
try{process.loadEnvFile(".env.local")}catch(e){if(e.code!=="ENOENT")throw e}
const mime={".html":"text/html; charset=utf-8",".css":"text/css",".js":"text/javascript",".mjs":"text/javascript",".svg":"image/svg+xml"};
const root=resolve("public");
const port=Number(process.env.PORT)||3000;
createServer(async(req,res)=>{
 try{
 const url=new URL(req.url,"http://localhost:"+port);
 if(url.pathname==="/api/booth"){
  // Preserve the actual local host for Origin validation.
  const request=new Request("http://"+req.headers.host+req.url,{method:req.method,headers:req.headers,...(["GET","HEAD"].includes(req.method)?{}:{body:req,duplex:"half"})});
  const r=await handle(request);res.writeHead(r.status,Object.fromEntries(r.headers));res.end(Buffer.from(await r.arrayBuffer()));return;
 }
 const path=resolve(root,"."+ (url.pathname==="/"?"/index.html":decodeURIComponent(url.pathname)));
 if(!path.startsWith(root+"/")){res.writeHead(403);res.end();return}
 const b=await readFile(path);res.writeHead(200,{"Content-Type":mime[extname(path)]||"application/octet-stream","Cache-Control":"no-cache","Referrer-Policy":"no-referrer"});res.end(b);
 }catch{res.writeHead(404);res.end("Not found")}
}).listen(port,"127.0.0.1",()=>console.log("Meme Booth: http://localhost:"+port));
