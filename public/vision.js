import {neededModels,matchPose} from "./pose-rules.js";
// Only official runtime/model assets are fetched. Camera frames never leave the browser.
const version="0.10.21",cdn="https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@"+version;
const models={
 hand:["HandLandmarker","hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",{numHands:2}],
 face:["FaceLandmarker","face_landmarker/face_landmarker/float16/1/face_landmarker.task",{numFaces:1,outputFaceBlendshapes:true}],
 pose:["PoseLandmarker","pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",{numPoses:1}]
};
let sdk, fileset, loaded=new Map();
async function load(name){
 if(loaded.has(name))return loaded.get(name);
 const pending=(async()=>{
 sdk??=import(cdn+"/vision_bundle.mjs");
 const lib=await sdk;
 fileset??=lib.FilesetResolver.forVisionTasks(cdn+"/wasm");
 const [ctor,path,opts]=models[name];
 const assets=await fileset;
 const settings={baseOptions:{modelAssetPath:"https://storage.googleapis.com/mediapipe-models/"+path,delegate:"CPU"},runningMode:"VIDEO",...opts};
 return lib[ctor].createFromOptions(assets,settings);
 })();
 loaded.set(name,pending);
 try{return await pending}catch(e){loaded.delete(name);sdk=undefined;fileset=undefined;throw e}
}
export async function createVision(poseId){
 const kinds=neededModels(poseId),instances=await Promise.all(kinds.map(load));
 const motion={};
 return {manual:!kinds.length, check(video,now){
  const data={};
  for(let i=0;i<kinds.length;i++){
   const result=instances[i].detectForVideo(video,now);
   if(kinds[i]==="hand")data.hands=result.landmarks||[];
   if(kinds[i]==="face"){data.face=result.faceLandmarks?.[0];data.blend=Object.fromEntries((result.faceBlendshapes?.[0]?.categories||[]).map(c=>[c.categoryName,c.score]));}
   if(kinds[i]==="pose")data.body=result.landmarks?.[0];
  }
  return matchPose(poseId,data,motion);
 }};
}
