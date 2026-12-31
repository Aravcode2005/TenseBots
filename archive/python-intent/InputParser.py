bool isSpecial(x):
   specialList=[".","{","}","(",")","#","!","&"]
   for i in range(0,len(specialList)):
       if(specialList[i]==x):
          return true
   return false
bool isLowercase(x):
   if(x>='a' and x<='z'):
       return true
   return false
bool isUppercase(x):
   if(x>='A' and x<='Z'):
        return true
   return false

bool isNumeric(x):
   if(x>='0' and x<='9'):
         return true
   return false

bool isValid(x):

if (isLowercase(x) or isUppercase(x) or isNumeric(x) or isSpecial(x)):
          return true
    return false 
         
def intentClassifier(userInput:str)->str:
   #So the API is of python and the neuralnetwork is written in C++     
   #--->POST /api/tensebots/query --->function isko recieve karega-->python-->the text-->to bridge
