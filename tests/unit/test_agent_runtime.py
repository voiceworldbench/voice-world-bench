import asyncio
from voice_agent.main import root_agent
from dotenv import load_dotenv

load_dotenv()

async def main():
    async for event in root_agent.run("What laptops do you have?"):
        print(event)

if __name__ == "__main__":
    asyncio.run(main())
