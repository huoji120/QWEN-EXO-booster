"""Independent full-routed NVFP4/FP32 LoRA numerics and CUDA graph probes."""
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from qwen_exo_booster.native_routed_lora_serving import RoutedLoRA, install_routed_lora

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
CODES = (0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.)


def _case(tokens=3, h=80, i=48, e=4, top=3, swapped=False):
    g = torch.Generator().manual_seed(8613 + tokens)
    layer = torch.nn.Module()
    layer.moe_tp_size = layer.moe_ep_size = 1
    layer.num_experts = layer.num_local_experts = e
    layer.top_k = top
    layer.quant_method = SimpleNamespace(load_up_proj_weight_first=False)
    layer.w13_blockscale_swizzled = None  # Allocated before quantization postload.
    layer.use_flashinfer_trtllm_moe = swapped
    layer.moe_runner_config = SimpleNamespace(is_gated=True,activation="silu",
        apply_router_weight_on_input=False,num_fused_shared_experts=0)
    for name, shape, k in (("w13",(e,2*i,h//2),h),("w2",(e,h,i//2),i)):
        setattr(layer,name+"_weight",torch.randint(0,256,shape,generator=g,dtype=torch.uint8).cuda())
        block_shape = shape[:-1] + (k//16,)
        blocks = .5 + torch.randint(0,4,block_shape,generator=g).float()*.25
        setattr(layer,name+"_weight_scale",blocks.to(torch.float8_e4m3fn).cuda())
    layer.w13_weight_scale_2 = (torch.rand(e,2,generator=g)*.2+.6).cuda()/h**.5
    layer.w2_weight_scale_2 = (torch.rand(e,generator=g)*.2+.6).cuda()/i**.5
    tensors = {n: {name: torch.randn(shape,generator=g)*.12 for name,shape in
        {"gate_a":(4,h),"gate_b":(i,4),"up_a":(4,h),"up_b":(i,4),
         "down_a":(4,i),"down_b":(h,4)}.items()} for n in range(e)}
    x = (torch.randn(tokens,h,generator=g)*.25).bfloat16().cuda()
    ids = torch.randint(0,e,(tokens,top),generator=g,dtype=torch.int32).cuda()
    weights = torch.rand(tokens,top,generator=g).cuda()
    weights /= weights.sum(-1,keepdim=True)
    state = RoutedLoRA(layer,tensors,rank=4,alpha=8.,layer_id=16)
    state.finalize()
    return layer,state,tensors,x,ids,weights


def _decode(packed, blocks, global_scale):
    packed,blocks = packed.cpu(),blocks.float().cpu()
    nibble = torch.stack((packed & 15,packed >> 4),-1).reshape(packed.shape[0],-1)
    lut = torch.tensor(CODES,dtype=torch.float32)
    return (lut[nibble.long()]*(blocks*global_scale.cpu()).repeat_interleave(16,-1)).bfloat16()


def _reference(layer, tensors, x, ids, weights, enabled=("gate","up","down")):
    x,ids,weights = x.cpu(),ids.cpu(),weights.cpu()
    i = layer.w13_weight.shape[1]//2
    swapped = int(layer.use_flashinfer_trtllm_moe)
    result = torch.zeros_like(x)
    matrices = {}
    for e in range(layer.num_experts):
        for name,half in (("gate",swapped),("up",1-swapped)):
            matrices[e,name] = _decode(layer.w13_weight[e,half*i:(half+1)*i],
                layer.w13_weight_scale[e,half*i:(half+1)*i],layer.w13_weight_scale_2[e,half])
        matrices[e,"down"] = _decode(layer.w2_weight[e],layer.w2_weight_scale[e],layer.w2_weight_scale_2[e])
    def projection(v,e,name):
        base = F.linear(v.float(),matrices[e,name].float()).bfloat16()
        if name not in enabled:
            return base
        delta = F.linear(F.linear(v.float(),tensors[e][name+"_a"]),tensors[e][name+"_b"])
        return base + delta.bfloat16()*2.
    for token in range(x.shape[0]):
        for slot in sorted(range(ids.shape[1]),key=lambda s:(int(ids[token,s]),s)):
            e = int(ids[token,slot])
            if e == -1:
                assert weights[token,slot] == 0
                continue
            v = x[token:token+1]
            gate,up = projection(v,e,"gate"),projection(v,e,"up")
            down = projection(F.silu(gate)*up,e,"down")
            result[token] += down[0]*weights[token,slot].bfloat16()
    return result


def _close(actual, expected):
    assert actual.dtype == torch.bfloat16
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual.cpu(),expected,rtol=.025,atol=.003)


@CUDA
@pytest.mark.parametrize("tokens,h,i,e,top", [(1,32,16,4,3),(65,80,48,4,3),(1,2560,640,12,10),(3,32,16,512,10)])
@pytest.mark.parametrize("swapped",[False,True])
def test_routed_full_projection_numerics(tokens,h,i,e,top,swapped):
    layer,state,tensors,x,ids,weights = _case(tokens,h,i,e,top,swapped)
    original = tuple(t.data_ptr() for t in (layer.w13_weight,layer.w2_weight))
    with torch.no_grad():
        result = state.forward_gpu(x,ids,weights)
    _close(result,_reference(layer,tensors,x,ids,weights))
    assert original == (state.w13.data_ptr(),state.w2.data_ptr())
    # Each projection independently participates, including gate/up before SiLU.
    for removed in ("gate","up","down"):
        wrong = _reference(layer,tensors,x,ids,weights,enabled=tuple(p for p in ("gate","up","down") if p != removed))
        assert not torch.allclose(result.cpu().float(),wrong.float(),rtol=.025,atol=.003)


@CUDA
def test_graph_replay_uses_changed_inputs_routes_weights_and_padding():
    layer,state,tensors,x,ids,weights = _case(tokens=5)
    ids[0] = torch.tensor([2,2,0],device="cuda",dtype=ids.dtype)
    ids[-1].fill_(-1)
    weights[-1].zero_()
    with torch.no_grad():
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                state.forward_gpu(x,ids,weights)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = state.forward_gpu(x,ids,weights)
        graph.replay()
        _close(captured,_reference(layer,tensors,x,ids,weights))
        x.neg_()
        ids[0] = torch.tensor([1,3,3],device="cuda",dtype=ids.dtype)
        weights[0] = torch.tensor([.7,.2,.1],device="cuda")
        graph.replay()
        _close(captured,_reference(layer,tensors,x,ids,weights))
        assert torch.count_nonzero(captured[-1]) == 0


@CUDA
def test_empty_input_and_install_rollback_keep_raw_storage():
    layer,state,tensors,x,ids,weights = _case(tokens=0)
    before = tuple(t.data_ptr() for t in (layer.w13_weight,layer.w2_weight))
    rollback = install_routed_lora(layer,tensors,layer_id=16)
    layer._qwen_exo_routed_lora.finalize()
    with torch.no_grad():
        assert layer._qwen_exo_routed_lora.forward_gpu(x,ids,weights).shape == x.shape
    rollback()
    rollback()
    assert not hasattr(layer,"_qwen_exo_routed_lora")
    assert before == (layer.w13_weight.data_ptr(),layer.w2_weight.data_ptr())


@CUDA
@pytest.mark.parametrize("bad",["missing_expert","rank","ep","interleaved","postload","fp16_adapter"])
def test_unsupported_installations_fail_closed(bad):
    layer,state,tensors,x,ids,weights = _case()
    rank = 4
    if bad == "missing_expert": del tensors[0]
    if bad == "rank": rank = 8
    if bad == "ep": layer.moe_ep_size = 2
    if bad == "interleaved": layer.inference_moe_w13_interleaved = True
    if bad == "postload": layer.g1_alphas = torch.ones(1)
    if bad == "fp16_adapter": tensors[0]["gate_a"] = tensors[0]["gate_a"].half()
    with pytest.raises(ValueError):
        install_routed_lora(layer,tensors,rank=rank,layer_id=16)
    assert not hasattr(layer,"_qwen_exo_routed_lora")
