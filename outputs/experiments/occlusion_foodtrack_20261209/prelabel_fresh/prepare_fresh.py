"""Reconstruct these model-free anchors and evidence from local original videos."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageOps
import cv2,json,hashlib
out=Path(__file__).resolve().parent
root=out.parents[3]
spec=[
    ("fresh_fixed_carrot_landing","BV1pq4y147jk","fixed",2895,
     "左手拿回并放下的带粉色薄层长方形橙色胡萝卜块；右侧一直放在板上的另一橙块排除。",
     "固定镜头内短时的明确悬空→接触不明→触板，未观察到入容器。该源曾用于12月8日的单帧几何对照，过渡区重新预标；与上一轮连续实验四个源不同。",
     [
       (2927,"held",[649,142,928,391],"左手握着带粉色薄面橙块，板面与块下缘间可见空隙和分离阴影。右方另一橙块忽略。"),
       (2929,"held",[638,211,901,419],"同一橙块继续向左下方运动，左手托住向板下降；底面仍与板面可辨分离。"),
       (2932,"unknown",[614,276,868,447],"指尖仍抓着橙块，前端靠近板面。阴影和边缘不足以肯定是否落板。"),
       (2937,"board",[611,307,860,450],"左手扶着该块的近端，块的长边已贴在案板表面；后续松手保持原位。"),
       (2947,"board",[606,325,853,455],"左手离开，目标长方块仍稳定平放在板面，粉色薄层面可辨。")
     ]),
    ("fresh_mobile_pale_gourd_landing","BV12a41187Ja","moving",3956,
     "从画面右上被右手抓住并回放到圆绿板前侧的浅绿色瓜条，移动中在手腕两侧各露出一端；后方绿板上的另一根细条不计。",
     "连续过渡为悬空→手遮挡→案板支撑。该源曾用于项目逐帧实验的其他时段；与上一轮连续实验四个源不同。此段背景钢件与绿板随拍摄位置连续平移。",
     [
       (3977,"held",[652,142,1280,320],"瓜条跨右腕两侧同时可见，离案板有明显间隔。框是同一瓜条可见端之并集，手腕遮住中间且右端裁切。"),
       (3979,"held",[492,242,1280,467],"目标从抬高位置连续下降，握持手臂两侧露出浅色条端，朝镜头的右端与绿板之间仍可见分离，板上另有一根瓜条。"),
       (3983,"unknown",[430,355,1047,521],"两端仍可追踪，持握手覆盖中段，瓜条方向开始趋平但接触线被手遮挡。"),
       (3989,"board",[420,372,1029,485],"案板前缘可见的近侧瓜条压着绿板，手在中间稳住。框仅包住属于该近侧瓜条的两个可见部分。"),
       (3992,"board",[422,381,1035,483],"近侧瓜条继续停在绿板上，右手固定中段，大刀在上方；后方平行瓜条排除。")
     ]),
]
sources={}
episodes=[]
for name,vid,camera,start,identity,coverage,anchors in spec:
 path=next((root/'待导入视频').glob('*'+vid+'*.mp4'))
 with path.open('rb') as f: sourcehash=hashlib.file_digest(f,'sha256').hexdigest()
 cap=cv2.VideoCapture(str(path))
 fps=cap.get(cv2.CAP_PROP_FPS)
 width,height=round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
 sources[vid]={"project_relative_path":path.relative_to(root).as_posix(),"source_sha256":sourcehash,"fps":fps,"native_wh":[width,height],"camera":camera,
               "camera_evidence":"背景钢件和案板随镜头轻微平移，固定背景对应连续。" if camera=="moving" else "左盘边界、板角和桌沿相对位置不变。"}
 frames=[]
 captures={}
 wanted={a[0] for a in anchors}
 assert cap.set(cv2.CAP_PROP_POS_FRAMES,start)
 for at in range(start,max(wanted)+1):
  ok,img=cap.read()
  assert ok and cap.get(cv2.CAP_PROP_POS_FRAMES)==at+1
  if at in wanted: captures[at]=img
 panel=Image.new('RGB',(1500,270),'#17212c')
 draw=ImageDraw.Draw(panel)
 draw.text((10,10),f'{name} | native {width} x {height} | {fps:.2f} fps',fill='white')
 for i,(f,s,box,obs) in enumerate(anchors):
  assert 0<=box[0]<box[2]<=width and 0<=box[1]<box[3]<=height
  img=captures[f]
  h=hashlib.sha256(img.tobytes()).hexdigest()
  assert cap.set(cv2.CAP_PROP_POS_FRAMES,f)
  ok,other=cap.read()
  assert ok and hashlib.sha256(other.tobytes()).hexdigest()==h
  frames.append({"frame":f,"state":s,"decoded_bgr_sha256":h,"food_box":box,"observation":obs})
  im=Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB)); preview=ImageOps.contain(im,(294,210))
  ImageDraw.Draw(preview).rectangle([box[0]*preview.width/width,box[1]*preview.height/height,box[2]*preview.width/width-1,box[3]*preview.height/height-1],outline='#ff5bbb',width=3)
  x=i*300+(300-preview.width)//2
  panel.paste(preview,(x,32))
  draw.text((i*300+10,245),f'F{f} {s}',fill='white')
 cap.release()
 panel.save(out/(name+'.jpg'),quality=95)
 episodes.append({"id":name,"source_id":vid,"identity":identity,"coverage":coverage,
                  "same_shot_start_frame":start,"anchors":frames})
finished={"format":"board-misuse/support-transition-v1","scope":"Two additional same-shot source videos outside latest four. Smaller pre-model visual audit; existing project sources. Both are held/board only.",
          "sources":sources,"episodes":episodes}
(out/'transition_truth.json').write_text(json.dumps(finished,ensure_ascii=False,indent=2)+chr(10),encoding='utf-8')
print([(r['id'],len(r['anchors'])) for r in episodes])
