"""Pinned release identities shared by the offline checker and the full run."""

SOURCE = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
EXPORT = "onnx-community/Qwen2.5-0.5B-Instruct"
EXPORT_REV = "22942cb7d7ba4cc81bb4673549ca4d4614469b5e"
PINS = {
    "model.safetensors": (SOURCE, REVISION, "model.safetensors", 988_097_824,
                          "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"),
    "model_int8.onnx": (EXPORT, EXPORT_REV, "onnx/model_int8.onnx", 512_096_557,
                        "41834041ab1b29eff9fc592f1a29a1844133aea35832ea9fa91682be13016100"),
    "tokenizer.json": (EXPORT, EXPORT_REV, "tokenizer.json", 7_031_673,
                       "a8506e7111b80c6d8635951a02eab0f4e1a8e4e5772da83846579e97b16f61bf"),
}

REORDERED = "f61d60c24759a3e10e814e873fc44601f9364bf41fc06cec486ac2285a127ef6"
ORDERS = {
    896: "37f50666193e7bdbe53ec1f0e644cbd9544fe5d801b3f0d4f915723388f50f4e",
    4864: "6954a5fe8def78ed1b18e70ada305c51a6fafb253651d22e7fb4a174a11a57a1",
}
