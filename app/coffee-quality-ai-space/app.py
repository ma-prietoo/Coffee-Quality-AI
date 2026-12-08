from pathlib import Path
import json, threading
import gradio as gr
import torch
from torchvision import transforms
from executorch.runtime import Runtime
from PIL import Image
BASE=Path(__file__).resolve().parent
config=json.loads((BASE/'dataset_config.json').read_text())
classes=config['classes']
transform=transforms.Compose([transforms.Resize((config['image_size'],config['image_size'])),transforms.ToTensor(),transforms.Normalize(config['mean'],config['std'])])
runtime=Runtime.get()
program=runtime.load_program(str(BASE/'coffee_quality.pte'))
method=program.load_method('forward')
lock=threading.Lock()
def predict(image):
    if image is None: raise gr.Error('Carga una fotografía de un grano individual.')
    x=transform(image.convert('RGB')).unsqueeze(0).contiguous()
    with lock, torch.inference_mode():
        z=method.execute([x])[0].clone()
        assert z.shape==(1,len(classes))
        p=torch.softmax(z,dim=1)[0].tolist()
    return {k:float(v) for k,v in zip(classes,p)}
with gr.Blocks() as demo:
    gr.Markdown('# Coffee Quality AI\nClasificación de un grano de café verde arábica · MobileNetV2 + ExecuTorch FP32\nCarga una imagen individual con fondo claro. Las probabilidades no son una certificación de calidad.')
    with gr.Row():
        image=gr.Image(type='pil',label='Fotografía del grano')
        result=gr.Label(num_top_classes=4,label='Predicción y probabilidades')
    gr.Button('Clasificar',variant='primary').click(predict,inputs=image,outputs=result,api_name='predict_classification')
    gr.Markdown('**Alcance:** Defect, Longberry, Peaberry y Premium. El prototipo requiere supervisión humana; puede cometer errores incluso con alta probabilidad. No evalúa humedad, inocuidad ni calidad sensorial.')
if __name__=='__main__': demo.launch()
