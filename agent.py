import asyncio
import json
import re
import os
import anthropic
from mcp.client.stdio import stdio_client, StdioServerParameters
from mcp.client.session import ClientSession
from config import ANTHROPIC_API_KEY, BRAVE_API_KEY

os.environ["ANTHROPIC_API_KEY"] = ANTHROPIC_API_KEY

async def get_ai_agent_signal_with_mcp():
    """
    MCP 서버(Brave Search)를 활용하여 Claude가 최신 뉴스를 검색하고 포지션 판단을 수행합니다.
    """

    # 1. MCP 서버 실행 파라미터 설정 (Brave Search MCP 구동)
    # npx를 통해 mcp-server-brave-search를 백그라운드에서 실행합니다.
    server_params = StdioServerParameters(
        command="npx",
        args=["-y", "@modelcontextprotocol/server-brave-search"],
        env={"BRAVE_API_KEY": BRAVE_API_KEY, **os.environ}
    )

    # 2. Context.md 로드 (정적 프롬프트)
    with open("Context.md", "r", encoding="utf-8") as f:
        system_context = f.read()

    # 3. System Prompt 구성 (캐시 컨트롤 적용)
    # Anthropic API 기준, system 파라미터에 cache_control을 부여합니다.
    system_message = [
        {
            "type": "text",
            "text": system_context,
            "cache_control": {"type": "ephemeral"} # 여기가 캐싱의 핵심입니다.
        }
    ]
    # 4. User Prompt 구성 (최근 뉴스 분석)
    user_message = "최근 뉴스를 검색하고 KOSPI 200 롱 포지션 진입 여부(GO/STOP)를 판단해주세요."

    # MCP 클라이언트 세션 연결
    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            
            # MCP 서버가 제공하는 도구(Tools) 목록 가져오기
            tools_response = await session.list_tools()
            mcp_tools = [{
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.inputSchema
            } for tool in tools_response.tools]

            client = anthropic.AsyncAnthropic()
            
            # 초기 메시지
            messages = [{"role": "user", "content": user_message}]
            
            print("🤖 Agent: 오늘자 시장 데이터 검색을 시작합니다...")

            # Agentic Loop (검색 -> 분석 -> 최종 답변)
            while True:
                response = await client.messages.create(
                    model="claude-haiku-4-5",
                    max_tokens=1000,
                    temperature=0.0,
                    system=system_message, #캐싱
                    tools=mcp_tools,
                    messages=messages
                )

                # Claude가 답변을 멈추고 Tool(검색)을 사용하겠다고 요청한 경우
                if response.stop_reason == "tool_use":
                    messages.append({"role": "assistant", "content": response.content})
                    
                    for content in response.content:
                        if content.type == "tool_use":
                            tool_name = content.name
                            tool_args = content.input
                            print(f"🔍 Agent 검색 중: [{tool_args.get('query', '검색어 없음')}]")
                            
                            # MCP 서버에 실제 검색 요청
                            tool_result = await session.call_tool(tool_name, tool_args)
                            
                            # 검색 결과를 Claude에게 다시 전달
                            messages.append({
                                "role": "user",
                                "content": [{
                                    "type": "tool_result",
                                    "tool_use_id": content.id,
                                    "content": tool_result.content[0].text
                                }]
                            })
                else:
                    # Tool 사용이 끝나고 최종 답변(JSON)이 도출된 경우 루프 종료
                    final_text = response.content[0].text
                    break

    # 4. JSON 파싱
    try:
        # 정규식을 사용하여 문자열 내에서 { 부터 } 까지의 구간만 안전하게 추출합니다.
        match = re.search(r'\{.*\}', final_text, re.DOTALL)
        if not match:
            raise ValueError("응답 텍스트에서 JSON 객체를 찾을 수 없습니다.")
            
        json_str = match.group(0)
        return json.loads(json_str)
    except Exception as e:
        print(f"🚨 파싱 에러: {e}")
        # LLM이 실제로 어떤 텍스트를 뱉었는지 확인하기 위한 디버깅 출력
        print(f"📝 원본 텍스트:\n{final_text}\n")
        return {"signal": "STOP", "confidence": 1.0, "reason": "시스템 에러로 강제 보류"}


# =====================================================================
# 실행 부분
# =====================================================================
async def main():
    # 이제 수동으로 뉴스를 넣어줄 필요가 없습니다!
    # Agent가 스스로 최신 뉴스를 검색하고 판단합니다.
    agent_response = await get_ai_agent_signal_with_mcp()
    
    print("\n==============================================")
    print("🎯 [AI Agent 리스크 분석 결과]")
    print(f"Signal     : {agent_response.get('signal')}")
    print(f"Confidence : {agent_response.get('confidence')}")
    print(f"Reason     : {agent_response.get('reason')}")
    print("==============================================")

if __name__ == "__main__":
    asyncio.run(main())