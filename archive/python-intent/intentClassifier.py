import json
import string 
import http 
import os
import torch 
import torch.nn as nn


def isValid(x):
  strix=string.punctuation
  for i in range(0,len(strix)):
    if(strix[i]==x):
       return True
  if(x>='a' and x <='z'  or x>='A' and x <='Z' or x>='0' and x <='9'):
       return True
  return False


def getchunks(text):
  arr=[]
  i=0
  n=len(text)
  while(i<n):
   if(isValid(text[i])):
      j=i
      chunk=""
      while(j<n and isValid(text[j])):
       chunk+=text[j]
       j+=1
      i=j
      arr.append(chunk)
   i+=1

  for i in range(0,len(arr)):
    word=text[i]
    for j in range(0,len(word)):
      print(word[j])
    print('\n')

  return arr
print (getchunks("Arav is a man"))
















