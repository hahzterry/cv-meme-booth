// Adapted from the provided project's meme_filter/qr_svg.py (MIT, Minh Tran).
// QR byte mode, ECC L, versions 1..6, mask 0; deliberately limited to 134 UTF-8 bytes.
// The invite URL contains a fragment token, not a query-string secret.
const specs=[[1,19,7,1,[]],[2,34,10,1,[6,18]],[3,55,15,1,[6,22]],[4,80,20,1,[6,26]],[5,108,26,1,[6,30]],[6,136,18,2,[6,34]]];
const arr=n=>Array(n).fill(0);
function mul(x,y){let r=0;while(y){if(y&1)r^=x;x<<=1;if(x&256)x^=0x11d;y>>=1}return r}
function ecc(data,degree){
 let poly=[1],root=1;for(let i=0;i<degree;i++){const next=arr(poly.length+1);poly.forEach((c,j)=>{next[j]^=c;next[j+1]^=mul(c,root)});poly=next;root=mul(root,2)}
 const rem=arr(degree);for(const b of data){const f=b^rem.shift();rem.push(0);if(f)for(let i=0;i<degree;i++)rem[i]^=mul(poly[i+1],f)}return rem
}
export function matrix(text){
 const payload=Buffer.from(text,"utf8"),spec=specs.find(s=>payload.length+2<=s[1]);if(!spec)throw Error("QR URL too long (max 134 bytes). Use a shorter hostname or event ID.");
 const [v,dataN,ecN,blocks,align]=spec,n=17+4*v,bits=[0,1,0,0];
 const push=b=>{for(let i=7;i>=0;i--)bits.push((b>>i)&1)};
 push(payload.length);for(const b of payload)push(b);bits.push(...arr(Math.min(4,dataN*8-bits.length)));while(bits.length%8)bits.push(0);
 const data=[];for(let i=0;i<bits.length;i+=8)data.push(bits.slice(i,i+8).reduce((a,b)=>(a<<1)|b,0));
 let pad=0;while(data.length<dataN)data.push(pad++%2===0?0xec:0x11);
 const blockSize=dataN/blocks,ds=Array.from({length:blocks},(_,i)=>data.slice(i*blockSize,(i+1)*blockSize)),es=ds.map(b=>ecc(b,ecN)),stream=[];
 for(let i=0;i<blockSize;i++)for(const b of ds)stream.push(b[i]);for(let i=0;i<ecN;i++)for(const b of es)stream.push(b[i]);
 const m=Array.from({length:n},()=>Array(n).fill(false)),f=Array.from({length:n},()=>Array(n).fill(false));
 const set=(r,c,value)=>{if(r>=0&&r<n&&c>=0&&c<n){m[r][c]=!!value;f[r][c]=true}};
 function finder(r0,c0){for(let dr=-1;dr<8;dr++)for(let dc=-1;dc<8;dc++){const inOuter=dr>=0&&dr<=6&&dc>=0&&dc<=6;const border=dr===0||dr===6||dc===0||dc===6;const core=dr>=2&&dr<=4&&dc>=2&&dc<=4;set(r0+dr,c0+dc,inOuter&&(border||core))}}
 finder(0,0);finder(0,n-7);finder(n-7,0);
 for(let i=8;i<n-8;i++){set(6,i,i%2===0);set(i,6,i%2===0)}
 for(const r of align)for(const c of align){if(f[r][c])continue;for(let dr=-2;dr<=2;dr++)for(let dc=-2;dc<=2;dc++)set(r+dr,c+dc,Math.max(Math.abs(dr),Math.abs(dc))!==1)}
 for(let i=0;i<9;i++)if(i!==6){f[8][i]=true;f[i][8]=true}
 for(let i=0;i<8;i++){f[8][n-1-i]=true;f[n-1-i][8]=true}set(n-8,8,true);
 let bit=0,up=true;
 for(let col=n-1;col>=1;col-=2){if(col===6)col--;for(let rr=0;rr<n;rr++){const r=up?n-1-rr:rr;for(let dc=0;dc<2;dc++){const c=col-dc;if(!f[r][c]){m[r][c]=bit<stream.length*8?!!((stream[bit>>3]>>(7-(bit%8)))&1):false;bit++}}}up=!up}
 for(let r=0;r<n;r++)for(let c=0;c<n;c++)if(!f[r][c]&&(r+c)%2===0)m[r][c]=!m[r][c];
 const format=0b111011111000100; // ECC L, mask 0.
 const at=i=>!!((format>>i)&1);
 for(let i=0;i<6;i++)m[8][i]=at(14-i);m[8][7]=at(8);m[8][8]=at(7);m[7][8]=at(6);
 for(let i=0;i<6;i++)m[5-i][8]=at(5-i);for(let i=0;i<8;i++)m[8][n-1-i]=at(i);for(let i=0;i<7;i++)m[n-7+i][8]=at(14-i);
 return m
}
export function svg(text){const m=matrix(text),n=m.length+8;let path="";m.forEach((row,y)=>row.forEach((v,x)=>{if(v)path+="M"+(x+4)+" "+(y+4)+"h1v1h-1z"}));return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 '+n+' '+n+'" width="720" height="720" role="img" aria-label="Event QR code" shape-rendering="crispEdges"><rect width="'+n+'" height="'+n+'" fill="#fff"/><path d="'+path+'" fill="#171219"/></svg>'}
