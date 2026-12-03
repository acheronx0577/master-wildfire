"""Export head_state.pt -> head.onnx (dynamic batch). Run once (needs torch+onnx+onnxscript)."""
import torch; from model import load
m=load('head_state.pt'); x=torch.randn(8,23)
torch.onnx.export(m,(x,),'head.onnx',input_names=['features'],output_names=['probs'],dynamic_axes={'features':{0:'n'},'probs':{0:'n'}},opset_version=17,dynamo=False)
print('wrote head.onnx')
