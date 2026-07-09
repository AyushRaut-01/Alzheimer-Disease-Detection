import requests
url='http://127.0.0.1:5000/predict'
with open('uploads/img_10.png','rb') as f:
	file_bytes = f.read()
files={'file': ('img_10.png', file_bytes, 'image/png')}
data={'age':65,'gender':'Male','xai_method':'gradcam'}
resp=requests.post(url,files=files,data=data)
print('status',resp.status_code)
print(resp.json() if resp.headers.get('content-type','').startswith('application/json') else resp.text)
