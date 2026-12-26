(shrInv[N,s,+,*,i0,n,r,k,l,W,A,R]) :=
(>[t]
	(in3[r,k,t,+])
	(>[]
		(preorder[N,+,t,n])
		(>[x]
			(placeVal[N,s,+,*,i0,t,W,A,x])
			(>[y]
				(placeVal[N,s,+,*,i0,r,W,R,y])
				(>[w]
					(in2[k,w,W])
					(mac[+,*,l,w,y,x])
				)
			)
		)
	)
)