(shlEq[N,s,+,*,i0,r,t,k,W,A,S]) :=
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