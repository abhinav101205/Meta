import gradio as gr
from env import OfficeEnv
from tasks import TASKS

env = OfficeEnv(TASKS["hard"])
state = env.reset()

def display(state):
    return (
        f"Text: {state.current_text}\n"
        f"Step: {state.step_count}\n"
        f"Remaining: {state.remaining_steps}\n"
        f"Score: {state.score:.2f}"
    )

def step_env(action, text):
    global state
    state, reward, done, _ = env.step({"action_type": action, "content": text})
    return display(state), f"Reward:{reward.value}"

with gr.Blocks() as app:
    state_box = gr.Textbox(lines=8)
    result_box = gr.Textbox(lines=3)
    reply = gr.Textbox()

    gr.Button("Reply").click(lambda x: step_env("reply", x), reply, [state_box, result_box])
    gr.Button("Classify").click(lambda x: step_env("classify", x), reply, [state_box, result_box])

    app.load(lambda: (display(state), "Ready"), outputs=[state_box, result_box])

app.launch()