(shrEq[N,s,+,*,i0,r,t,k,l,W,A,R]) :=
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