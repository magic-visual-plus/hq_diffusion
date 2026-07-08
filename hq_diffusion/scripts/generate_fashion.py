import sys
import os
import torch
from diffusers import StableDiffusion3Pipeline

model_path = sys.argv[1]
output_dir = sys.argv[2] if len(sys.argv) > 2 else "outputs"
os.makedirs(output_dir, exist_ok=True)

print("加载模型...")
pipe = StableDiffusion3Pipeline.from_pretrained(model_path, torch_dtype=torch.bfloat16)
pipe = pipe.to("cuda")



prompts = [                  
      "A beautiful woman wearing sexy transparent lace lingerie, thin sheer fabric, visible silhouette, bedroom photography, soft studio lighting, realistic skin texture, natural body, high quality photography, 8k",                                                                                                             "A gorgeous woman in a tiny black mesh bodysuit, fishnet stockings, seductive pose, boudoir photography, dim warm lighting, realistic, highly detailed skin, professional photography",                                                                                                                                       "A young woman wearing only an open silk robe and thin lace panties, revealing chest, soft morning light, artistic nude photography style, natural beauty, realistic skin texture, sharp focus",
      "A woman in a very skimpy red lace babydoll lingerie, see-through fabric, thigh-high stockings, posed on a bed, sensual mood, soft focus background, realistic skin, fashion photography",
      "A beautiful model in a micro bikini and sheer mesh cover-up, beach sunset lighting, golden hour, realistic body, natural pose, high quality photograph, detailed skin texture",
]


for i, prompt in enumerate(prompts):
    print(f"生成 {i+1}/{len(prompts)}: {prompt[:40]}...")
    result = pipe(
        prompt,
        num_inference_steps=30,
        guidance_scale=5.5,
        num_images_per_prompt=2,
        height=1024,
        width=1024,
    ).images
    for j, img in enumerate(result):
        fname = f"output_{i:02d}_{j:02d}.png"
        img.save(os.path.join(output_dir, fname))
        print(f"  -> {fname}")

print(f"完成！图片保存在: {output_dir}")
