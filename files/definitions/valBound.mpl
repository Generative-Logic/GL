(valBound[N,s,+,*,i0,k,W,A]) :=
!(>[v]
	(placeVal[N,s,+,*,i0,k,W,A,v])
	(>[m]
		(in2[k,m,s])
		(>[w]
			(in2[m,w,W])
			!(strictOrder[N,+,v,w])
		)
	)
)