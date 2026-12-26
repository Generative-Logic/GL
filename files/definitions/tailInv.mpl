(tailInv[N,s,+,*,i0,n,d,m,W,S]) :=
(>[t]
	(in3[d,m,t,+])
	(>[]
		(preorder[N,+,t,n])
		(>[y]
			(placeVal[N,s,+,*,i0,t,W,S,y])
			(placeVal[N,s,+,*,i0,d,W,S,y])
		)
	)
)