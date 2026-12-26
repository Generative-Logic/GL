(factSeq[N,s,+,i0,i1,n,P]) :=
(&
	(sequence[N,+,i0,n,P])
	(&
		(in2[i0,i1,P])
		(>[j,x]
			(in2[j,x,P])
			(>[]
				(inSequence[N,j,s])
				(=[x,j])
			)
		)
	)
)