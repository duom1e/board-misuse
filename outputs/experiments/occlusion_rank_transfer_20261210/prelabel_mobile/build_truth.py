"""Lock the visual mobile-camera references and reproduce native-frame evidence."""
from pathlib import Path
import hashlib
import json
import cv2
from PIL import Image, ImageDraw, ImageFont
from explore import file_for

ROOT=Path("D:/CodexProjects/board-misuse")
HERE=Path(__file__).resolve().parent
CASES={
"BV1Vc411b7ov": [
    (10189,(10184,10194),"刀、碗、透明盘相对画幅同时移动，台面结构未切换。",
     [("yolk_right","container",[426,228,461,265],"右侧黄色蛋黄状食材，清楚落在有卷边的透明浅盘内白色食材层上。")],
     [("empty_white_bowl","empty_container",[521,183,605,273],"椒磨左侧白碗前后可见内壁和空碗底，近右缘受椒磨遮挡。"),("steel_knife","tool",[404,129,547,216],"白碗左上刀刃连刀柄完整可辨，无食材附着。")]),
    (13860,(13848,13868),"钢台反射、橱柜接缝和案板边连续平移，前后均为同一镜头。",
     [("lifted_poultry","held",[393,103,649,266],"厨师单手托举带腿禽类，腿部和案板有明确间隙。"),("spice_in_shallow_bowl","container",[420,286,539,327],"案板上浅碟内可辨的棕色碎调料，旁边/前景的禽类部位未纳入。")],
     []),
    (13928,(13920,13936),"背景钢台横梁、板缘和浅碗共同右移，镜头未切。",
     [("poultry_row","board",[167,122,756,326],"后排四只带腿禽类连成一组，足腿边和最低可见部分接触案板。前排散件与容器不纳入。")],
     []),
    (27732,(27725,27738),"同一勺装填过程，锅柄端点和左侧台面线相对画幅连续右移。标注点在勺中食材与手持壳还未接触前。",
     [("yellow_spoonful","held",[365,74,478,166],"高处勺内可辨认的黄色碎状混合食材，悬在空蛋壳上方。框仅围可见食材，排除金属柄、下方手和壳。")],
     []),
],
"BV1Mg411U7SV": [
    (2000,(1986,2014),"圆板轮廓、背景钢孔和木台位置缓慢移动，同镜头内手把条肉在板上方翻动。",
     [("raised_pork_strip","held",[0,101,1042,453],"镜头前由手托起的狭长带皮五花肉。板上大张肉与手中肉条分开。手掌、桌上的大张肉不计入框。")],
     []),
    (2160,(2148,2175),"托盘两侧边沿与外侧案板圆弧连续轻移，内部肉块堆叠保持。",
     [("pork_cube_heap","container",[160,0,1132,720],"金属托盘内堆叠的五花肉切块，近端和后端被画幅裁切。按可见整组给框。")],
     []),
],
"BV1Zq4y1j7mm": [
    (755,(751,759),"手持镜头横移，板边、桌边、后方器具同步改变画面位置。前后洋葱切配画面连续。",
     [("sliced_onion_pile","board",[1026,384,1280,661],"绿案板右缘切配的紫洋葱片和碎块，不包括上方整半只及零星散屑。")],
     [("knife_blade","tool",[904,151,1280,230],"由右手握住的水平刀身，刀缘沾的极少洋葱碎屑不构成食材组。只标刀身。")]),
    (777,(773,778),"红桌、餐盘卷边和白椅轮廓在同镜头有连续细微位移，下一道剪切发生在这一标注之后。",
     [("burger_in_tray","container",[382,212,850,544],"方金属餐盘托着主体汉堡，记面包、芝士及肉饼可见整体。")],
     []),
],
}
def sha_file(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()
def result():
    data={"sources":{},"frames":[]}
    d_imgs=[]
    for vid,rows in CASES.items():
        path=file_for(vid)
        cap=cv2.VideoCapture(str(path))
        assert cap.isOpened()
        fps=cap.get(cv2.CAP_PROP_FPS)
        wh=[int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT)]
        data["sources"][vid]={"project_relative_path":path.relative_to(ROOT).as_posix(),"source_sha256":sha_file(path),
                              "fps":fps,"native_wh":wh,"camera":"moving",
                              "prior_use_note":"Existing project videos. BVID not used in immediately preceding ranking comparison. Some frames were used in earlier, separate contact experiments; no model outputs used for the present food/distractor markup."}
        for frame,near,note,m_targets,m_distractors in rows:
            actual=[]
            for f in [near[0],frame,near[1]]:
                assert cap.set(cv2.CAP_PROP_POS_FRAMES,f)
                ok,bgr=cap.read()
                assert ok and cap.get(cv2.CAP_PROP_POS_FRAMES)==f+1
                actual.append(bgr)
            current=actual[1]
            targets=[{"id":i,"state":s,"box":b,"details":v} for i,s,b,v in m_targets]
            distractors=[{"id":i,"kind":s,"box":b,"details":v} for i,s,b,v in m_distractors]
            for a in targets+distractors:
                x1,y1,x2,y2=a["box"]
                assert 0<=x1<x2<=wh[0] and 0<=y1<y2<=wh[1]
            data["frames"].append({"video":vid,"frame":frame,"decoded_bgr_sha256":hashlib.sha256(current.tobytes()).hexdigest(),
                "observation":note,"motion_review_frames":[near[0],frame,near[1]],"targets":targets,"distractors":distractors})
            d_imgs.append((vid,frame,near,actual,targets,distractors))
        cap.release()
    stage=HERE/"truth.pending"
    stage.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    stage.replace(HERE/"truth.json")
    return d_imgs
def evidence(s):
    w,h=410,257
    canvas=Image.new("RGB",(1230,h*len(s)),(25,29,36))
    draw=ImageDraw.Draw(canvas)
    font=ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf",15)
    for row,(vid,f,near,images,t,d) in enumerate(s):
        y0=h*row
        for j,(p,a) in enumerate(zip([*near[:1],f,*near[1:]],images,strict=True)):
            img=Image.fromarray(cv2.cvtColor(a,cv2.COLOR_BGR2RGB))
            size=img.size
            img.thumbnail((w,230))
            x=j*w+(w-img.width)//2
            canvas.paste(img,(x,y0))
            draw.text((x+3,y0+232),f"{vid} F{p} "+("previous" if j==0 else "anchor" if j==1 else "next"),font=font,fill="white")
            if j==1:
                sx,sy=img.width/size[0],img.height/size[1]
                for boxes,color in ((t,"#74fac4"),(d,"#f6ab57")):
                    for r in boxes:
                        b=r["box"]
                        x1,y1,x2,y2=x+sx*b[0],y0+sy*b[1],x+sx*b[2],y0+sy*b[3]
                        draw.rectangle((x1,y1,x2,y2),outline=color,width=3)
                        draw.text((x1+3,y1+3),r.get("state",r.get("kind")),font=font,fill=color,stroke_width=2,stroke_fill="#101820")
    canvas.save(HERE/"mobile_motion_and_boxes.jpg",quality=93)
if __name__=="__main__":
    evidence(result())

