#!/bin/bash

function completed(){
  code=$?
  if [ $code  -ne 0 ] ; then

   echo " Failed with a exit code of $? "

   exit 1

  fi

  echo " Success "

}

git add .

completed

echo "Do you want \to create a new branch or switch branches?"

echo "Enter yes or Yes or YES or Y or y"

read output 

if [[  $output == "yes" || $output == "Yes" ||  $output == "YES" || $output == "Y" || $output == "y" ]] ; then

   echo "Create a branch (a) , switch branches (b) , both (c)"

   read option

   if [   "$option" == "a" ]; then
 
      echo "Enter the name of the branch you want to create"

      read branchname

      git branch $branchname
      
      completed  
  

  elif [  "$option" == "b" ]; then 

        echo "Enter a valid branch name for swtiching....."

        read branchex

        git switch  $branchex
        
        completed
               
  elif [ "$option" == "c" ];  then 
        
      echo "Enter the name of the branch you want to create"

      read branchname

      git branch $branchname

      echo "Syncing......"

      echo "Enter a valid branch name for switching"

      read branchex

      git switch  $branchex

      echo "Done!"
     
      completed
   fi

fi  


gitbranch=$(git branch --show-current)

echo "Pushing to $gitbranch"

git push origin  "$gitbranch"

completed


exit 0
