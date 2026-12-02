(placeVal[N,s,+,*,i0,n,W,A,v]) :=
!(>[T]
	(sequence[N,+,i0,n,T])
	!(&
		(>[i,t]
			(in2[i,t,T])
			!(>[a]
				(in2[i,a,A])
				(>[w]
					(in2[i,w,W])
					!(in3[a,w,t,*])
				)
			)
		)
		(fold[N,s,+,+,T,i0,n,v])
	)
)