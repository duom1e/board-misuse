"""Build frozen native-image annotations and compact evidence for fixed camera."""
import hashlib
import json
from pathlib import Path
import cv2
from PIL import Image, ImageDraw, ImageOps

ROOT=Path("D:/CodexProjects/board-misuse")
OUT=Path(__file__).resolve().parent
RECORDS=[
 ("BV1ux411g7tW",2607,"手示范扶板动作，板上没有食材，刀斜放。背景与前后静止。",
  [],[
   ("knife","tool",[64,54,175,470],"刀柄和刀身，刀面有反光。"),
   ("wooden_board","bare_board",[0,96,852,480],"可见空木板；画面右部有手遮挡，边缘部分出画。")
  ]),
 ("BV1ux411g7tW",8913,"白浅碟中有蒜末，碟左另有独立一组蒜末直接在木板上。相邻帧同机位。",
  [
   ("garlic_in_dish","container",[460,302,691,390],"主体是浅碟里浅黄色蒜末，不含碟的边缘。"),
   ("garlic_on_board","board",[253,320,400,414],"碟左较连贯的蒜末堆，忽略上方零散粒。")
  ],[
   ("knife_edge","tool",[0,358,192,480],"左下斜入画面的厨刀刀身，没有与目标蒜末重合。")
  ]),
 ("BV1ux411g7tW",10800,"绿甜椒切半后放在木板上，底部实接触。机位在该近景段稳定。",
  [("green_pepper","board",[155,24,790,349],"贴木板的绿椒片，不含背景手。")],[]),
 ("BV1ux411g7tW",11483,"演示者在面前举着一小块带浅棕色皮的食材；后方柜和水池在相邻帧不动。",
  [("raised_ginger_piece","held",[473,103,503,124],"食材被拇指和指尖夹住，与台面无接触，目标较小，仅框露出部分。")],
  [("small_spoon","tool",[383,80,404,123],"左侧另一只手高举小银匙，勺上无清晰食材。")]),
 ("BV1dh41187N8",1350,"固定俯拍刀工教学，后侧厨房金属台位置稳定。白色切片在白色板中央。",
  [("stacked_white_slices","board",[249,467,396,613],"案板中央整齐的一叠白切片，独立于刀边的另一片。")],
  [("parked_knife","tool",[284,185,480,256],"上方台面闲置的第二把刀，右端裁出。")]),
 ("BV1dh41187N8",13320,"教师双手托住白色细丝展示，台面和刀柄在相邻帧稳定。细丝与板面之间有清楚间隙。",
  [("raised_white_shreds","held",[307,325,480,563],"白色主体和最长可见下垂的白丝，右端被画面裁切。")],[]),
 ("BV1dh41187N8",13950,"相隔 21 秒的第二段展示，镜头对准同一工作台。板上另有一小堆白丝。",
  [
   ("raised_white_shreds","held",[204,232,365,350],"夹在两手中并下垂的白色细丝，和板上那组分开。"),
   ("board_white_shreds","board",[175,484,324,592],"板面中心的浅白细丝堆，低对比，框覆盖可见边缘。")
  ],[
   ("parked_cleaver","tool",[0,711,232,846],"画面下缘的刀柄和部分刀面，无食材与之重合。")
  ]),
 ("BV1nm4y1Z7qs",450,"首个削皮段落内钢盘、台面和地砖的边缘在前后各 0.6 秒位置稳定。土豆由手托在托盘上方。",
  [
   ("raised_potato","held",[286,54,408,193],"手托且与盘面分离的黄色土豆，当前可看到没有接触托盘。"),
   ("tray_peeled_potato","container",[142,205,209,290],"托盘左侧独立黄色已剥皮土豆，下面接触钢盘。"),
   ("tray_unpeeled_potato","container",[211,205,302,275],"黄色土豆右侧的独立带皮土豆，下面接触钢盘。")
  ],[])
]

def source_for(video):
 return next((ROOT/"待导入视频").glob(f"*{video}*.mp4"))

def build():
 sources={}
 frames=[]
 panels=[]
 for v,f,obs,food,neg in RECORDS:
  path=source_for(v)
  cap=cv2.VideoCapture(str(path))
  assert cap.isOpened()
  width,height=[int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT)]
  with path.open("rb") as stream:
   digest=hashlib.file_digest(stream,"sha256").hexdigest()
  sources[v]={"project_relative_path":path.relative_to(ROOT).as_posix(),"source_sha256":digest,
              "fps":cap.get(cv2.CAP_PROP_FPS),"native_wh":[width,height],"camera":"fixed"}
  assert cap.set(cv2.CAP_PROP_POS_FRAMES,f)
  ok,bgr=cap.read()
  assert ok and cap.get(cv2.CAP_PROP_POS_FRAMES)==f+1
  assert bgr.shape[:2]==(height,width)
  frame={"video":v,"frame":f,"decoded_bgr_sha256":hashlib.sha256(bgr.tobytes()).hexdigest(),
         "observation":obs,"targets":[{"id":i,"state":s,"box":b,"details":d} for i,s,b,d in food],
         "distractors":[{"id":i,"kind":s,"box":b,"details":d} for i,s,b,d in neg]}
  frames.append(frame)
  image=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
  draw=ImageDraw.Draw(image)
  for obj in frame["targets"]+frame["distractors"]:
   x1,y1,x2,y2=obj["box"]
   assert 0<=x1<x2<=width and 0<=y1<y2<=height
   col="#6cf0c1" if "state" in obj else "#ffac68"
   draw.rectangle(obj["box"],outline=col,width=3)
   pos=(x1+2,min(height-18,y2-16))
   draw.text(pos,obj["id"],fill=col,stroke_width=1,stroke_fill="#152432")
  panels.append((f,v,image))
  cap.release()
 out={"sources":sources,"frames":frames,
      "scope":"Frame and ROI membership locked from original pixels before model inference. Only marked food groups and nonfood objects are evaluated. Fixed class refers to selected segment and adjacent frames."}
 temp=OUT/"truth.tmp"
 temp.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
 temp.replace(OUT/"truth.json")
 sheet=Image.new("RGB",(1440,562),"#1b2430")
 labels=ImageDraw.Draw(sheet)
 for i,(f,v,im) in enumerate(panels):
  im=ImageOps.contain(im,(350,252))
  x=(i%4)*360
  y=(i//4)*280
  sheet.paste(im,(x+(360-im.width)//2,y+22+(252-im.height)//2))
  labels.text((x+7,y+4),f"{v} · F{f}",fill="#ffffff")
 sheet.save(OUT/"fixed_evidence.jpg",quality=93)
 print(len(frames),"frames",len(sources),"sources",sum(len(r["targets"]) for r in frames),"food groups",sum(len(r["distractors"]) for r in frames),"nonfood regions")
if __name__=="__main__":
 build()
