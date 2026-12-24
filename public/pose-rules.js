// Heuristic recreational pose matching on normalized landmarks, not a trained meme classifier.
// Rules intentionally return a boolean rather than pretending to report a clinical confidence score.
export const neededModels = id => {
 if(id==="hide_the_pain_harold")return [];
 if(id==="disappointed_fan")return ["pose"];
 if(["the_rock_eyebrow","monkey_puppet","surprised_pikachu","speed_trying_not_to_laugh","megamind_no_bitches","chill_guy"].includes(id))return ["face"];
 if(["thumbs_up_cat","peace_out","success_kid","leo_pointing","one_does_not_simply","trade_offer","six_seven_kid"].includes(id))return ["hand"];
 return ["hand","face"];
};
const d=(a,b)=>a&&b?Math.hypot(a.x-b.x,a.y-b.y):Infinity;
const mid=(a,b)=>a&&b?{x:(a.x+b.x)/2,y:(a.y+b.y)/2}:null;
const fingers=h=>[8,12,16,20].map((tip,i)=>d(h[tip],h[0])>d(h[tip-2],h[0])*1.19 && d(h[tip],h[tip-3])>d(h[tip-1],h[tip-3])*1.12);
const open=h=>fingers(h).filter(Boolean).length>=3;
const indexOnly=h=>{const f=fingers(h);return f[0]&&!f[1]&&!f[2]&&!f[3]};
const palm=h=>h[9]||h[0];
const handSize=h=>Math.max(d(h[0],h[9]),.025);
export function matchPose(id,{hands=[],face=null,blend={},body=null}={},motion={}){
 const two=hands.length>=2,a=hands[0],b=hands[1];
 const head=face&&mid(face[234],face[454]),width=face?Math.max(d(face[234],face[454]),.06):.15;
 const mouth=face&&mid(face[13],face[14]),chin=face?.[152];
 const near=(point,target,m=.28)=>d(point,target)<width*m;
 const score=k=>Number(blend[k]||0);
 const smile=(score("mouthSmileLeft")+score("mouthSmileRight"))/2;
 const brows=Math.max(score("browInnerUp"),score("browOuterUpLeft"),score("browOuterUpRight"));
 switch(id){
 case "absolute_cinema":return !!(two&&head&&open(a)&&open(b)&&palm(a).y<head.y+width*.9&&palm(b).y<head.y+width*.9&&Math.abs(palm(a).x-palm(b).x)>width*1.1);
 case "shocked_black_guy":return !!(two&&face&&((near(palm(a),face[234],.62)&&near(palm(b),face[454],.62))||(near(palm(b),face[234],.62)&&near(palm(a),face[454],.62))));
 case "thinking_monkey":return !!(face&&hands.some(h=>near(h[8],chin,.32)||near(h[8],face[61],.24)||near(h[8],face[291],.24)));
 case "shushing":return !!(mouth&&hands.some(h=>indexOnly(h)&&near(h[8],mouth,.30)&&Math.abs(h[8].x-h[6].x)<Math.abs(h[8].y-h[6].y)*.8));
 case "roll_safe":return !!(face&&hands.some(h=>indexOnly(h)&&(near(h[8],face[127],.31)||near(h[8],face[356],.31))));
 case "thumbs_up_cat":return !!hands.some(h=>fingers(h).every(x=>!x)&&h[4].y<h[2].y-handSize(h)*.38&&d(h[4],h[5])>handSize(h)*.6);
 case "peace_out":return !!hands.some(h=>{const f=fingers(h);return f[0]&&f[1]&&!f[2]&&!f[3]&&d(h[8],h[12])>handSize(h)*.22});
 case "success_kid":return !!hands.some(h=>fingers(h).every(x=>!x)&&d(h[4],h[5])<handSize(h)*1.1);
 case "leo_pointing":return !!hands.some(indexOnly); // forward vs sideways can't be reliably separated from 2D landmarks
 case "one_does_not_simply":return !!hands.some(h=>d(h[4],h[8])<handSize(h)*.36&&fingers(h).slice(1).filter(Boolean).length>=2);
 case "trade_offer":return !!(two&&d(palm(a),palm(b))<Math.max(handSize(a),handSize(b))*.8&&d(a[12],b[12])<Math.max(handSize(a),handSize(b))*.85);
 case "khaby_lame":return !!(two&&chin&&open(a)&&open(b)&&palm(a).y>chin.y-width*.1&&palm(b).y>chin.y-width*.1&&Math.abs(palm(a).y-palm(b).y)<width*.75);
 case "six_seven_kid":{
   if(!two||!open(a)||!open(b)){motion.last=0;motion.swaps=0;return false}
   const sorted=[a,b].sort((x,y)=>palm(x).x-palm(y).x),delta=palm(sorted[0]).y-palm(sorted[1]).y;
   const sign=Math.abs(delta)>.045?Math.sign(delta):0;
   if(sign&&motion.last&&motion.last!==sign)motion.swaps=(motion.swaps||0)+1;
   if(sign)motion.last=sign;
   return (motion.swaps||0)>=2;
 }
 case "disappointed_fan":{
   if(!body)return false;const l=[body[13],body[15],body[23]],r=[body[14],body[16],body[24]];
   if([...l,...r].some(p=>!p||(p.visibility??1)<.5))return false;
   const shoulder=d(body[11],body[12]);return d(l[1],l[2])<shoulder*.45&&d(r[1],r[2])<shoulder*.45&&l[0].x<l[2].x-shoulder*.12&&r[0].x>r[2].x+shoulder*.12 || d(l[1],l[2])<shoulder*.45&&d(r[1],r[2])<shoulder*.45&&l[0].x>l[2].x+shoulder*.12&&r[0].x<r[2].x-shoulder*.12;
 }
 case "the_rock_eyebrow":return !!face&&Math.abs(score("browOuterUpLeft")-score("browOuterUpRight"))>.25&&Math.max(score("browOuterUpLeft"),score("browOuterUpRight"))>.32;
 case "monkey_puppet":return !!face&&(Math.min(score("eyeLookInLeft"),score("eyeLookOutRight"))>.25||Math.min(score("eyeLookOutLeft"),score("eyeLookInRight"))>.25);
 case "surprised_pikachu":return !!face&&score("jawOpen")>.35&&Math.min(score("eyeWideLeft"),score("eyeWideRight"))>.13&&brows>.18;
 case "speed_trying_not_to_laugh":return !!face&&Math.min(score("eyeSquintLeft")+.6*score("eyeBlinkLeft"),score("eyeSquintRight")+.6*score("eyeBlinkRight"))>.35&&score("jawOpen")<.13;
 case "megamind_no_bitches":return !!face&&width>.37&&brows>.28&&Math.max(score("eyeLookUpLeft"),score("eyeLookUpRight"))>.16;
 case "chill_guy":return !!face&&score("jawOpen")<.12&&smile>.13&&smile<.65;
 default:return false;
 }
}
