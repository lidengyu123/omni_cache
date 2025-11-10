import asyncio
import aiohttp  # 需要安装aiohttp库

async def send_single_request(session, url, data):
    async with session.post(url, json=data) as response:
        return await response.json()

async def main():
    url = "http://127.0.0.1:9555/v1/completions"
    
    # 准备两条不同的请求数据
    requests_data = [
        {
            "model": "PanguProMoE",
            "prompt": ["请介绍一下苏州，不少于50字"],
            "max_tokens": 12,
            "temperature": 0,
            "top_p": 1,
            "top_k": 1
        },
        {
            "model": "PanguProMoE",
            "prompt": ["请介绍一下苏州，不少于50字"],
            "max_tokens": 12,
            "temperature": 0,
            "top_p": 1,
            "top_k": 1
        }
    ]
    
    async with aiohttp.ClientSession() as session:
        # 并发发送所有请求
        tasks = [send_single_request(session, url, data) for data in requests_data]
        responses = await asyncio.gather(*tasks)
        
        # 处理所有响应
        for i, response in enumerate(responses):
            print(f"响应 {i+1}: {response}")

# 运行异步主函数
asyncio.run(main())