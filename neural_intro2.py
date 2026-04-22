
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import pickle
#from IPython.core.display import display, HTML
#display(HTML("<style>div.output_scroll { height: unset; }</style>"))
import matplotlib.animation as animation
import time
i_nodes=784
h_nodes = 300
o_nodes=10

f= pd.read_csv('mnist_train_10000.csv', encoding='ms932', sep=',',header=None)

data=f.values
index = np.arange(len(f))
np.random.shuffle(index)

#no_of_trains =2000
no_of_trains =int(input('何回学習しますか？'))
train_index = index[0:no_of_trains]



input = np.asfarray(data[train_index,1:]) / 255.0 
labels = data[train_index,0]


fig=plt.figure()
imgList=[]
count =0
#imgs = np.asfarray(f[:,1:]) / 255.0
for label, img in zip(labels,input):
    
    
    
    if label == 2:
        image_array=np.asfarray(img).reshape((28,28))
        ax = fig.add_subplot(2,5,count+1)
        ax.imshow(image_array,cmap='Greys',interpolation='None')
        ax.axis("off")
        
        count+=1
        if count ==10:
            break
        #label = np.argmax(zz)
        #ax.text(0.4,0.4, 'Correct Label:'+ str(c)+'\n Predict Value:'+str(label), size = 18,linespacing = 2)
plt.show()
        
    
