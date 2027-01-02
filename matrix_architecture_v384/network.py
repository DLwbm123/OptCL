"""Reuse the prior DeiT-Tiny weight mapping at its original 224px resolution."""
from pathlib import Path
from safetensors.torch import load_file
from torch import nn
from torchvision.models.vision_transformer import VisionTransformer

weights=Path(__file__).resolve().parent.parent/"transfer_matrix_v169/resources/weights.safetensors"


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone=VisionTransformer(image_size=224,patch_size=16,num_layers=12,num_heads=3,
                                        hidden_dim=192,mlp_dim=768,dropout=0.,attention_dropout=0.)
        self.backbone.heads=nn.Identity()
        self.head=nn.Linear(192,65)
        raw=load_file(str(weights))
        assert sum(p.numel() for p in raw.values())==5717416
        pos=raw.pop("pos_embed")
        assert pos.shape==(1,197,192)
        converted={"encoder.pos_embedding":pos}
        mapping={"cls_token":"class_token","patch_embed.proj":"conv_proj","norm":"encoder.ln"}
        layers={"norm1":"ln_1","norm2":"ln_2","attn.proj":"self_attention.out_proj",
                "mlp.fc1":"mlp.0","mlp.fc2":"mlp.3"}
        for name,value in raw.items():
            if name.startswith("head."):
                continue
            if name=="cls_token":
                key=mapping[name]
            else:
                sub,suffix=name.rsplit(".",1)
                if name.startswith("blocks."):
                    _,number,part=sub.split(".",2)
                    prefix="encoder.layers.encoder_layer_"+number+"."
                    key=prefix+("self_attention.in_proj_"+suffix if part=="attn.qkv"
                                else layers[part]+"."+suffix)
                else:
                    key=mapping[sub]+"."+suffix
            assert key not in converted
            converted[key]=value
        self.backbone.load_state_dict(converted,strict=True)
        assert sum(x.numel() for x in self.parameters())==5536961
        assert len(list(self.parameters()))==152

    def forward(self,x):
        return self.head(self.backbone(x))
