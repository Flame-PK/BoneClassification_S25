import numpy as np
from sklearn import svm
from sklearn import preprocessing
from sklearn.datasets import make_blobs
from sklearn.inspection import DecisionBoundaryDisplay
import matplotlib.pyplot as plt

def main():
    # Features imported from Important_features.xlsx
    dataPoints = [[46.99254, 16.2821], [62.18978, 22.6001], [148.4551, 66.6983], [91.04507, 66.6983], [43.84592, 8.67534], [82.97293, 33.6345], [107.1383, 41.8794], [73.38321, 27.0514], [43.69787, 17.7819], [59.92261, 17.0796], [49.94692, 15.2795], [74.85461, 27.019], [81.428, 34.0227], [104.5988, 48.5769], [52.05539, 13.9694], [60.13381, 24.0528]]
    npData = np.array(dataPoints)
    classes = np.array([0,0,1,1,1,1,1,1,0,0,1,1,1,1,1,0])

    # Not in Use
    # Scales data to remove extreme data points from data set
    # scaledData = preprocessing.StandardScaler().fit_transform(npData)

    # uses so far the svm linear kernel
    # For now to represent dataset and fitting of SVM to dataset
    # Later use is to use more complicated kernels
    bon = svm.SVC(kernel="linear")
    bon.fit(npData,classes)

    # Prints Accuray score 
    print(bon.score(npData, classes))
    
    plt.title("SVM dataset")

    ###
    ### For Ploting and Displaying Hyperplane and Margin
    ### From Sklearn - Doc 
    ### Date Written 2/18/25
    ### Jacob
    ###
    plt.scatter(npData[:, 0], npData[:, 1], c=classes, s=30, cmap=plt.cm.Paired)
    ax = plt.gca()
    # Displays margins
    DecisionBoundaryDisplay.from_estimator(
        bon,
        npData,
        plot_method="contour",
        colors="k",
        levels=[-1, 0, 1],
        alpha=0.5,
        linestyles=["--", "-", "--"],
        ax=ax,
    )
    # plot support vectors
    ax.scatter(
        bon.support_vectors_[:, 0],
        bon.support_vectors_[:, 1],
        s=100,
        linewidth=1,
        facecolors="none",
        edgecolors="k",
    )
    plt.show()
    

main()