import argparse
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info


def load_model(model_id="Qwen/Qwen3-VL-2B-Instruct"):
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_id,
        device_map="auto",
        torch_dtype="auto",          # 自动选择精度
        attn_implementation="sdpa",  # 可选，加速注意力计算
    )
    processor = AutoProcessor.from_pretrained(model_id)
    return model, processor


def infer(model, processor, image_path: str, prompt: str, max_new_tokens=256):
    # 构造对话消息，支持本地路径或 URL
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    # 应用聊天模板并处理视觉信息
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    # 部分版本会生成 token_type_ids，需要移除
    inputs.pop("token_type_ids", None)

    generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)

    # 裁掉输入部分的 token，只解码生成内容
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return output_text[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="图像路径")
    parser.add_argument("--prompt", required=True, help="提示词")
    parser.add_argument("--model_id", default="Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    args = parser.parse_args()

    model, processor = load_model(args.model_id)
    result = infer(model, processor, args.image, args.prompt, args.max_new_tokens)
    print("模型输出：\n", result)