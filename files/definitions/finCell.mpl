(finCell[N,i0,i1,+,*,k,e,i,X,Z,G,h]) :=
!(>[l]
	(in3[l,k,i,+])
	(>[x]
		(in2[i,x,X])
		(>[z]
			(in2[i,z,Z])
			(>[g]
				(in2[l,g,G])
				!(&
					(preorder[N,*,e,l])
					(carryCell[i0,i1,x,z,g,h])
				)
			)
		)
	)
)