(valBoundLaw[N,s,+,*,i0,k,j,W,A]) :=
(>[v]
	(placeVal[N,s,+,*,i0,k,W,A,v])
	(>[w]
		(in2[j,w,W])
		(strictOrder[N,+,v,w])
	)
)