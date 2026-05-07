import asyncio

class MockSpeechAsyncClient:
    async def recognize(self, **kwargs):
        class MockResponse:
            def __init__(self):
                self.results = []
        return MockResponse()

class MockTextToSpeechAsyncClient:
    async def synthesize_speech(self, **kwargs):
        class MockResponse:
            def __init__(self):
                self.audio_content = b"mock audio content"
        return MockResponse()

