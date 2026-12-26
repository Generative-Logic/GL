(ks6[N,+,i0,i1,n,X,Z,H,Q,e]) :=
!(>[d]
	(in[d,N])
	(>[G]
		(sequence[N,+,i0,n,G])
		(>[P]
			(ks5[N,+,i0,i1,n,X,Z,G,P,d])
			!(&
				(prefixLevel[N,+,i0,i1,n,d,G,P,H,Q])
				(in3[d,d,e,+])
			)
		)
	)
)