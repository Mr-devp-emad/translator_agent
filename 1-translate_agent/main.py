from agents import Agent, Runner, RunConfig, OpenAIChatCompletionsModel
from openai import AsyncOpenAI
from dotenv import load_dotenv
import os
import asyncio
import chainlit as cl

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai/"

if not GEMINI_API_KEY:
    raise ValueError("Can't found api key")

external_client = AsyncOpenAI(
    api_key=GEMINI_API_KEY,
    base_url=BASE_URL
)

model = OpenAIChatCompletionsModel(
    model="gemini-2.5-flash",
    openai_client=external_client
)

config = RunConfig(
    model=model,
    model_provider=external_client,
    tracing_disabled=True
)

agent = Agent(
    name="Translator Agent",
    instructions="You are a translator agent that can translate text from one language to another.",
    model=model,
)


@cl.on_chat_start
async def on_chat_start():
    await cl.Message(content="I'm your translator agent. Want to translate text from one language to another?").send()

@cl.on_message
async def on_message(message: cl.Message):
    user_input = message.content
    res = await Runner.run(starting_agent=agent, input=user_input, run_config=config)
    await cl.Message(content=res.final_output).send()







