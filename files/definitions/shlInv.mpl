(shlInv[N,s,+,*,i0,n,r,k,W,A,S]) :=
(>[t]
	(in3[r,k,t,+])
	(>[]
		(preorder[N,+,t,n])
		(>[x]
			(placeVal[N,s,+,*,i0,t,W,S,x])
			(>[y]
				(placeVal[N,s,+,*,i0,r,W,A,y])
				(>[w]
					(in2[k,w,W])
					(in3[w,y,x,*])
				)
			)
		)
	)
)