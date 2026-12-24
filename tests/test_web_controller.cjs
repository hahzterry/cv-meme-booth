const fs=require('fs'), vm=require('vm'), assert=require('assert');
const html=fs.readFileSync('web/index.html','utf8');
const ids=[...html.matchAll(/\bid="([^"]+)"/g)].map(m=>m[1]);
class El {
 constructor(){this.events={};this.dataset={};this.children=[];this.attrs={};this.value="";this.style={};this._classes=new Set();this.classList={add:(x)=>this._classes.add(x),remove:(x)=>this._classes.delete(x),contains:(x)=>this._classes.has(x),toggle:(x,t)=>{let on=t??!this._classes.has(x);on?this._classes.add(x):this._classes.delete(x);return on;}}}
 addEventListener(event, fn){this.events[event]=fn}
 set innerHTML(v){this._html=v;this.children=[]}
 get innerHTML(){return this._html || ""}
 appendChild(c){this.children.push(c);return c}
 querySelector(s){this.queries??={};return this.queries[s]??=new El()}
 querySelectorAll(){return []}
 setAttribute(k,v){this.attrs[k]=v}
 removeAttribute(k){delete this.attrs[k]}
 getAttribute(k){return this.attrs[k] || null}
 focus(){} select(){} remove(){} click(){}
 showModal(){this.open=true}
 close(){this.open=false;this.events.close?.()}
 decode(){return Promise.resolve()}
 getContext(){return {fillRect(){},fillText(){},save(){},beginPath(){},rect(){},clip(){},drawImage(){},restore(){}}}
 toBlob(fn){fn(new Blob(["mock"],{type:"image/png"}))}
}
const elems=Object.fromEntries(ids.map(id=>[id,new El()]));
elems.resSelect.options=[];
const filters=[...html.matchAll(/data-filter="([^"]+)"/g)].map(m=>{const e=new El();e.dataset.filter=m[1];return e});
const doc={getElementById:id=>elems[id],querySelectorAll:q=>q==="#filterChips .filter-tab"?filters:[],createElement:()=>new El(),body:new El(),addEventListener(){}};
const catalog=JSON.parse(fs.readFileSync('memes_catalog.json','utf8'));
let es;
const ctx={document:doc,window:{addEventListener(){}},console,URL,Blob,Date,JSON,Math,Number,String,Boolean,Object,Array,Map,Set,confirm:()=>true,setTimeout:(fn,ms)=>{if(ms===1000) queueMicrotask(fn);return 1},clearTimeout(){},setInterval(){},clearInterval(){},EventSource:class {constructor(){es=this} close(){}},fetch:async url=>({ok:true,headers:{get:()=>"image/jpeg"},json:async()=>url==="/api/catalog"?catalog:{},blob:async()=>new Blob(["jpg"],{type:"image/jpeg"})})};
vm.createContext(ctx);vm.runInContext(fs.readFileSync('web/catalog.js','utf8'),ctx);vm.runInContext(fs.readFileSync('web/app.js','utf8'),ctx);
assert.equal(elems.memeGrid.children.length,21);
assert(elems.memeGrid.children[0].innerHTML.includes("absolute_cinema.jpg"));
assert.equal(elems.btnSnap.disabled,true);
 elems.memeGrid.children[0].querySelector('[data-act="preview"]').events.click();
 assert(elems.posePreviewDialog.open);
 assert.equal(elems.posePreviewTitle.textContent,"Absolute Cinema");
 elems.closePosePreview.events.click();
 assert.equal(elems.posePreviewDialog.open,false);
(async()=>{
 await new Promise(setImmediate);
 assert.equal(elems.memeGrid.children.length,21);
 assert(elems.memeGrid.children[0].innerHTML.includes("Absolute Cinema"));
 assert(elems.memeGrid.children[0].innerHTML.includes("absolute_cinema.jpg"));
 elems.poseSearch.value="thumbs up";elems.poseSearch.events.input();assert.equal(elems.memeGrid.children.length,1);
 elems.poseSearch.value="";elems.poseSearch.events.input();
 filters.find(x=>x.dataset.filter==="Facial Expressions").events.click();assert.equal(elems.memeGrid.children.length,6);
 filters[0].events.click();
 elems.viewMode.events.change({target:{value:"meme"}});assert(elems.memeGrid.children[0].innerHTML.includes("absolute_cinema.jpg"));
 elems.viewMode.events.change({target:{value:"guest"}});assert(!elems.memeGrid.children[0].innerHTML.includes("absolute_cinema.jpg"));
 es.onmessage({data:JSON.stringify({active_meme_id:"absolute_cinema",mode:"split",reason:"Both hands raised",trained_counts:{},fps:25})});
 assert.equal(elems.memeTitle.textContent,"Cinema Pose");
 assert.equal(elems.btnSnap.disabled,false);
 await elems.btnSnap.events.click();
 assert(elems.photoDialog.open);
 await elems.downloadCard.events.click();
 elems.closePhoto.events.click();
 assert.equal(elems.photoDialog.open,false);
 es.onerror();
 assert.equal(elems.btnSnap.disabled,true);
 assert.equal(elems.memeGrid.children.length,21);
 elems.viewMode.events.change({target:{value:"meme"}});
 assert(elems.memeGrid.children[0].innerHTML.includes("absolute_cinema.jpg"));
 console.log("PASS: mocked DOM controller init, 21 entries, guest/demo, search, six face filters, state update, countdown, capture preview, card export handler and close.");
})().catch(e=>{console.error(e);process.exit(1)});
