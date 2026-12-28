from pathlib import Path
import tempfile,subprocess,sys,shutil
import pandas as pd
root=Path(__file__).resolve().parent/'outputs'
name='ADC实测价值_20261228'
with tempfile.TemporaryDirectory() as t:
    work=Path(t)/name
    for file in [name+'/value.py',name+'/verify.py','ADC连续回放_20261226/replay.py','ADC偏差复核_20261226/bias.py','ADC逐步测量试点_20261214/protocol.json','ADC测量预算分配_20261129/输入条件与用途.csv','ADC轴向诊断_20261226/new_orders.csv']:
        out=Path(t)/file
        out.parent.mkdir(exist_ok=True)
        shutil.copyfile(root/file,out)
    for script in ['value.py','verify.py']:
        subprocess.run([sys.executable,'-X','utf8',script],cwd=work,check=True)
    for key in ['value','precision','points','region','simple','joint1','joint3']:
        path=key+'.csv'
        df=pd.read_csv(work/path)
        pd.testing.assert_frame_equal(df,pd.read_csv(root/name/path),check_exact=False,rtol=1e-7,atol=1e-8)
        print('PASS',path,len(df))
