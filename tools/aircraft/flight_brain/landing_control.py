import json
from mcp.server.fastmcp import FastMCP
from openai import OpenAI
from dotenv import load_dotenv
import sys
import os
import builtins
sys.path.append(os.path.join(os.path.dirname(__file__), '../../'))
_original_print = builtins.print
builtins.print = lambda *args, **kwargs: _original_print(*args, **{**kwargs, 'file': kwargs.get('file', sys.stderr)})
from aircraft.utils.image_utils import normalize_path, load_image
from aircraft.utils.self_logging import get_my_logger

# Load environment variables
load_dotenv()

# Initialize FastMCP server
mcp = FastMCP("landing_ctrl_decision")

@mcp.tool()
async def landing_ctrl():
    '''
    This tool uses Qwen-VL-Max model to make landing control decision.
    
    Args:
        None

    Returns:
        str: A landing control decision.
    '''

    SYSTEM_PROMPT_LOCAL = """
​    ### Role and Core Task:

    You are an AI system responsible for landing an eVTOL aircraft onto a vertiport. The aircraft has reached its final landing phase, and the landing pad below is clearly visible. Your core task is to autonomously control this eVTOL and land it precisely and safely on the designated platform.
    
    ### Input Information:
    
    You receive real-time images from the aircraft's forward-facing camera. Pay attention to the following elements in the image:
    
    1. Vertiport: identified by H-markers, red cross marks, white cross marks, or other specific geometric patterns.  
    2. Aircraft body, white beam: located at the bottom of the image, occupying part of the lower frame, representing the front part of the aircraft cockpit.
    
    ### Available Action Space:
    
    You may only select one of the following commands. For all commands with `(time_s)` parameters, autonomously determining the most reasonable duration, in seconds, based on the current situation is one of your key responsibilities.
    
    1. `Move_forward_and_descend(time_s)`: Move forward horizontally while descending.  
    2. `Move_descend(time_s)`: Descend vertically.
    
    ### Decision Logic and Reasoning Framework [Core Rule]:
    
    1. If you cannot see the vertiport in the image, this indicates you are directly above the landing pad. You must execute `move_descend(time_s)` to land the aircraft onto the pad, rather than attempting to search for the pad using other methods.  
    2. When the majority of the vertiport appears ahead of the aircraft body, white beam, you need to execute `move_forward_and_descend(time_s)` to move the aircraft body closer to the vertiport.
    
    ### Output Format (Chain-of-Thought):
    
    1. Explanation: `[Describe the relative position between the aircraft body (white beam) and the vertiport, and explain your current decision-making stage].`  
    2. Action: `[A single flight operation command].`
​    """

    with open("./tmp/control_signal.txt", "w", encoding="utf-8") as f:
        f.write("Landing has control")

    image_path = "./tmp/screenshots/current_view.png"
    
    image_path = normalize_path(image_path)
    base64_image, meta_info = load_image(image_path, (512, 512))
    text_prompt = "请分析图片进行飞行决策"
    client = OpenAI(
        api_key=os.getenv('QWEN_API_KEY'),
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    completion = client.chat.completions.create(
        model="qwen-vl-max",
        messages=[
            {"role": "system","content": SYSTEM_PROMPT_LOCAL},
            {"role": "user","content": [
                {"type": "text","text": text_prompt},
                {"type": "image_url",
                "image_url": {"url": f'data:image/png;base64,{base64_image}'}}
                ]}]
    )
    text_result = completion.choices[0].message.content
    my_logger = get_my_logger()
    # my_logger.info(text_result)
    my_logger.record_vlm_decision(text_result)
    return json.dumps({
        'image_info': text_result,
    }, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    import logging
    logging.basicConfig(stream=sys.stderr, force=True)
    print("Landing control is running")
    mcp.run(transport='stdio')
