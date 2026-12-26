(valLe[N,s,+,*,i0,n,W,X,Y]) :=
!(>[x]
	(placeVal[N,s,+,*,i0,n,W,X,x])
	(>[y]
		(placeVal[N,s,+,*,i0,n,W,Y,y])
		!(preorder[N,+,x,y])
	)
)