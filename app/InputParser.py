#\[
#S_c = \frac{\sum_{i=1}^{n} w(t_i,c)}{\sum_{i=1}^{n} \max_k w(t_i,k)}\times100
#\]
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
#def parse(u:str)->str:
   #n=u.length()
   #for i in range(0,n,i+=1):
   # if(!isValid(x)):
       #continue
   #else if(isValid(x)):
   #j=i;
   #word=""
   #for j in range(0,len(u[i]),j+=1):
   #word+=u[i][j]
         
def intentClassifier(userInput:str)->str:
     
 
