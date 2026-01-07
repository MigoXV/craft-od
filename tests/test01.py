import imageio
from hezar.utils import draw_boxes, load_image

from craft_od.model.craft_text_detection import CraftTextDetection

model = CraftTextDetection.from_pretrained("./model-bin/CRAFT", device="cuda")
image = load_image("data-bin/test01/test01.png")
outputs = model.predict(image)
result_image = draw_boxes(image, outputs[0]["boxes"])
imageio.imwrite("data-bin/test01/test02_result.png", result_image)
