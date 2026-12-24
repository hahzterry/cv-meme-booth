import test from "node:test";
import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import {matchPose,neededModels} from "../public/pose-rules.js";
import {matrix,svg} from "../tools/qr.mjs";
test("poses implement explicit rules; no empty input yields a false success",async()=>{
 const poses=JSON.parse(await readFile("server/assets/catalog.json","utf8"));
 assert.equal(poses.length,21);assert.equal(new Set(poses.map(x=>x.id)).size,21);
 assert.equal(poses.filter(p=>neededModels(p.id).length===0).length,1);
 for(const p of poses)assert.equal(matchPose(p.id,{}),false,p.id);
 const face=Array.from({length:478},()=>({x:.5,y:.5}));
 assert(matchPose("the_rock_eyebrow",{face,blend:{browOuterUpLeft:.7,browOuterUpRight:.1}}));
 assert(!matchPose("the_rock_eyebrow",{face,blend:{browOuterUpLeft:.2,browOuterUpRight:.2}}));
 assert(matchPose("chill_guy",{face,blend:{mouthSmileLeft:.3,mouthSmileRight:.3}}));
 assert(!matchPose("hide_the_pain_harold",{face}));
});
test("QR version bounds and SVG",()=>{
 for(const n of [1,30,60,100,134]){const m=matrix("a".repeat(n));assert(m.length>=21&&m.length<=41); assert.equal(m[0][0],true);assert(m.every(r=>r.length===m.length))}
 assert.throws(()=>matrix("a".repeat(135)));assert(svg("example").includes("shape-rendering"));
});
