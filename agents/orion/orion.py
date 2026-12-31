import asyncio
import httpx
from pathlib import Path

HERE = Path(__file__).resolve().parent

class CustomError(Exception):
    pass
def createResult(question,answer):
    return f"{question}:{answer}"
async def Orion(content:str)->str:
  try:
   with open(HERE / "Orion.txt","r",encoding="utf-8") as file:
      rolesandres=file.read()
   with open(HERE / "TenseBots.txt","r",encoding="utf-8") as intent:
      inference=intent.read()
   modelInfo={
          "model": "qwen3:1.7b" ,
          "messages":[
          {
          "role": "system",
          "content":f"Your are Orion, and you  work for TenseBots, your roles and responsibilites are {rolesandres} ,the company information is {inference}"
          },
          { 
          "role": "user",
          "content":content
          }          
                      ],
          "stream": False
          }
   async with httpx.AsyncClient(timeout=300) as client:
          llmResp= await client.post("http://localhost:11434/api/chat",json = modelInfo)
  except httpx.RequestError as e:
       print(f'Couldnt reach the server:{e}')
       return ""
  except httpx.HTTPStatusError as e:
        print(f"Server returned error {e.response.status_code}: {e.response.text}")
        return ""    
  print(f'{llmResp.status_code}')
  if  llmResp.status_code!=200:
        return ""
  
  data=llmResp.json()
  finalResponse = data["message"]["content"]
  if finalResponse:
        print(f'{finalResponse}')
        return finalResponse

  print(f'Sorry we couldnt fetch the final output')
  return ""
async def query():
  resp=input("Ask a question-Y/N?")
  if resp=='Y':
     question=input("What would you like to ask?")
     answer= await Orion(question)
     print(answer)
     with open(HERE / "logs/orionMetrics2.txt","a",encoding="utf-8") as metrics:
       metrics.write(createResult(question,answer))
       metrics.write("\n")
       metrics.write("#" * 50)
       metrics.write("\n")
     await query()
  return
 
print(asyncio.run(query()))	
