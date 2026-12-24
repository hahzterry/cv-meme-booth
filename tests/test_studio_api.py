import sys, pathlib, types, io, threading, time, json, urllib.request, urllib.error, tempfile
from PIL import Image, ImageDraw
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
import os
os.chdir(ROOT)
# Optional stub only for testing in environments without OpenCV.
if "--mock-encoder" in sys.argv:
    fake=types.ModuleType("cv2"); fake.IMWRITE_JPEG_QUALITY=1
    def encode(ext,ary,params):
        im=Image.fromarray(ary[:,:,::-1]); output=io.BytesIO()
        im.save(output,"JPEG",quality=params[-1])
        return True,np.frombuffer(output.getvalue(),dtype=np.uint8)
    fake.imencode=encode; sys.modules["cv2"]=fake
from meme_filter.web_server import WebStreamServer
catalog=json.loads(pathlib.Path('memes_catalog.json').read_text())
assert len(catalog)==21 and len(set(x["id"] for x in catalog))==21
state={"active_meme_id":"absolute_cinema","manual_meme_id":None,"confidence":0.95,"reason":"Both hands raised","fps":25,"cam_w":1280,"cam_h":720,"hold_progress":1,"mode":"split","engine":"hybrid","debug":False,"face_expressions":True,"trained_counts":{}}
def control(key,value):
 if key=="preview": state["manual_meme_id"]=value or None
 if key=="mode": state["mode"]=value
 if key=="engine":state["engine"]=value
 server.update_state(state)
 return {"toast":"Saved control"}
server=WebStreamServer("127.0.0.1",0,control,base_dir=pathlib.Path.cwd(),catalog=catalog,cameras_provider=lambda:{"local":[{"name":"Test Camera","id":"local:0","path":"Test device"}]})
server.start()
base=f"http://127.0.0.1:{server._server.server_address[1]}"
def get(path):
 try:
  with urllib.request.urlopen(base+path,timeout=3) as r: return r.status,r.read()
 except urllib.error.HTTPError as e:return e.code,b''
assert get("/api/snapshot.jpg")[0]==503
def post(origin,content):
 req=urllib.request.Request(base+"/control",data=json.dumps({"key":"mode","value":"split"}).encode(),headers={"Content-Type":content,"Origin":origin})
 try:
  with urllib.request.urlopen(req,timeout=3) as r:return r.status
 except urllib.error.HTTPError as e:return e.code
assert post("https://other.invalid","application/json")==403
assert post(base,"text/plain")==415
assert post(base,"application/json")==200
im=Image.new("RGB",(1280,720),"#271b30"); d=ImageDraw.Draw(im)
d.rectangle((30,30,1250,690),outline="#eb5ea0",width=10); d.text((50,65),"Synthetic test frame - not an actual portrait",fill="white")
arr=np.array(im)[:,:,::-1].copy()
server.update_cam_frame(arr,capture_available=False); assert get("/api/snapshot.jpg")[0]==503
stop=threading.Event()
def loop():
 while not stop.is_set():
  server.update_cam_frame(arr); server.update_state(state); stop.wait(.15)
threading.Thread(target=loop,daemon=True).start()
assert get("/api/catalog")[0]==200
for _ in range(20):
    status,data=get('/api/snapshot.jpg')
    if status==200:break
    time.sleep(.1)
assert status==200
with Image.open(io.BytesIO(data)) as img: assert img.size==(1280,720) and img.format=="JPEG"
stop.set()
time.sleep(.2)
time.sleep(3.1)
assert get("/api/snapshot.jpg")[0]==503
server.stop()
print("PASS: 21 image catalog, local command, cross-origin rejection, invalid content type rejection, missing/placeholder/stale frame rejection, and valid JPEG capture endpoint.")
