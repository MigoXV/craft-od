from hezar.models import Model
from hezar.utils import load_image, draw_boxes, show_image
import PIL
import imageio
from hezar.models.text_detection.craft import CraftTextDetection
model = Model.load("./model-bin/CRAFT", device="cuda")
image = load_image("data-bin/test01/test01.png")
outputs = model.predict(image)
result_image = draw_boxes(image, outputs[0]["boxes"])
# show_image(result_image, "text_detected")
# Save the result image
imageio.imwrite("data-bin/test01/test01_result.png", result_image)
