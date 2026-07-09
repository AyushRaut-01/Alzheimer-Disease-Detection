import requests
import os
url='http://127.0.0.1:5000/predict'
methods=['gradcam','shap','lime']
upload_files = os.listdir('uploads')
if not upload_files:
    raise SystemExit('No files in uploads/')
sample = os.path.join('uploads', upload_files[0])
for m in methods:
    with open(sample,'rb') as f:
        file_bytes = f.read()
    files={'file': ('img_10.png', file_bytes, 'image/png')}
    data={'age':65,'gender':'Male','xai_method':m}
    resp=requests.post(url,files=files,data=data)
    print(m, 'status', resp.status_code)
    try:
        j=resp.json()
        print('xaiImage present:', bool(j.get('xaiImage')))
        if j.get('xaiImage'):
            print('xai length', len(j.get('xaiImage')))
    except Exception as e:
        print('resp not json', resp.text)
