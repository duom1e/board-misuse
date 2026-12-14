"""Write the matched empty-dish negatives using native image coordinates."""
import hashlib
import json
import cv2
from PIL import Image, ImageDraw
from build_fixed import OUT, source_for

VID = "BV1ux411g7tW"
ROWS = [
 (8866, [378,244,703,424], [77,102,194,211], [257,322,377,420]),
 (8877, [368,247,677,425], [288,120,450,222], [251,323,372,420]),
]


def main():
    prior = json.loads((OUT/"truth.json").read_text(encoding="utf8"))
    meta = prior["sources"][VID]
    cap = cv2.VideoCapture(str(source_for(VID)))
    result = []
    sheet = Image.new("RGB",(852,1008),"#192430")
    draw = ImageDraw.Draw(sheet)
    try:
        for i,(frame,dish,held,board) in enumerate(ROWS):
            assert cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
            ok,bgr=cap.read()
            assert ok and cap.get(cv2.CAP_PROP_POS_FRAMES)==frame+1
            row={"video":VID,"frame":frame,"decoded_bgr_sha256":hashlib.sha256(bgr.tobytes()).hexdigest(),
                 "observation":"固定镜头内白碟尚未接到蒜末。刀面承托蒜末悬于板上，碟左另有少量蒜末留在板上。",
                 "targets":[{"id":"garlic_carried_by_knife","state":"held","box":held,"details":"由刀面承托的白黄色蒜末，和碟底有可见间隔。"},
                            {"id":"garlic_on_board","state":"board","box":board,"details":"留在板上的蒜末，白碟尚未接触此食材组。"}],
                 "distractors":[{"id":"empty_white_dish","kind":"empty_container","box":dish,"details":"可见碟内为空，刀上食材与碟底分离。外框覆盖整个可见白碟。"}]}
            result.append(row)
            im=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
            imdraw=ImageDraw.Draw(im)
            imdraw.rectangle(dish,outline="#ffb07a",width=3)
            imdraw.rectangle(held,outline="#55efb7",width=3)
            imdraw.rectangle(board,outline="#55efb7",width=3)
            y=i*504
            draw.text((10,y+5),f"{VID} F{frame}   orange: empty dish   green: food groups",fill="#ffffff")
            sheet.paste(im,(0,y+23))
    finally:
        cap.release()
    obj={"sources":{VID:meta},"frames":result,"scope":"Supplemental controls only. Both negatives show the same dish and are not independent scenes. The filled dish in frame 8913 was locked separately. No model output used in visual annotation."}
    p=OUT/"extra_empty.tmp"
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    p.replace(OUT/"extra_empty.json")
    sheet.save(OUT/"empty_dish_evidence.jpg",quality=93)


if __name__=="__main__":
    main()
