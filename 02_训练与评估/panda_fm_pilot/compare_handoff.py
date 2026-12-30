"""Same test layout and same 32-demo model, with and without an expert prefix."""
import json
import numpy as np
from compare_video import mj,RUN,choose,PilotScene,expert,evaluated,SIDE,Poster,STEPS,save

def main():
    row,seen=choose()
    pid=row['plan_id']
    folder=RUN/'handover32'
    results=list(map(json.loads,(folder/'cases.jsonl').read_text().splitlines()))
    r,=[x for x in results if x['plan_id']==pid and x['branch']=='pre' and x['set']=='test']
    cut=r['switch']*STEPS
    scene=PilotScene(render=False)
    try:
        ref,close,ticks,phases=expert(scene,row)
        raw=evaluated(RUN/'eval32',row,ref,32)
        raw.name='32 条  ·  自主'
        trial=evaluated(folder,row,ref,32,handoff=True)
        trial.name='32 条  ·  交接'
        assert cut+36*STEPS==trial.end
        np.testing.assert_array_equal(ref.q[:cut+1].astype('f4'),trial.q[:cut+1].astype('f4'))
        scene.m.vis.global_.offwidth=max(scene.m.vis.global_.offwidth,SIDE)
        scene.m.vis.global_.offheight=max(scene.m.vis.global_.offheight,SIDE)
        with mj.Renderer(scene.m,height=SIDE,width=SIDE) as renderer:
            poster=Poster(scene,renderer,row,seen,[ref,raw,trial],close,ticks,phases,trial.end*.002,cut)
            save(RUN/f'{pid}号_自主和交接诊断.mp4',RUN/f'{pid}号_交接诊断.png',poster)
    finally:
        scene.close()
if __name__=='__main__':
    main()
